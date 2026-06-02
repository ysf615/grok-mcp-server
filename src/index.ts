#!/usr/bin/env node
/**
 * MCP Server for xAI Grok Image Generation with OAuth 2.1 support.
 *
 * Acts as its own OAuth Authorization Server so Claude.ai can connect.
 * The "OAuth login" presents a form where the user enters their XAI_API_KEY.
 * That key is stored server-side and mapped to a bearer token returned to Claude.
 *
 * Required env vars:
 *   BASE_URL      — public URL of this server (e.g. https://your-app.up.railway.app)
 *
 * Optional env vars:
 *   XAI_API_KEY   — if set, skips the OAuth key-entry form (single-tenant mode)
 *   PORT          — HTTP port (default: 3000)
 */
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import express, { Request, Response, NextFunction } from "express";
import { z } from "zod";
import axios, { AxiosError } from "axios";
import crypto from "crypto";

// ── Constants ─────────────────────────────────────────────────────────────────
const XAI_API_BASE = "https://api.x.ai/v1";
const DEFAULT_MODEL = "grok-imagine-image";
const CODE_TTL_MS = 10 * 60 * 1000; // 10 minutes

// ── In-memory OAuth stores ────────────────────────────────────────────────────
interface OAuthClient {
  client_id: string;
  client_secret: string;
  redirect_uris: string[];
  client_name?: string;
}
interface AuthCode {
  client_id: string;
  redirect_uri: string;
  xai_api_key: string;
  expires_at: number;
  code_challenge?: string;
  code_challenge_method?: string;
}
interface AccessToken {
  xai_api_key: string;
  client_id: string;
}

const oauthClients = new Map<string, OAuthClient>();
const authCodes = new Map<string, AuthCode>();
const accessTokens = new Map<string, AccessToken>();

// ── Helpers ───────────────────────────────────────────────────────────────────
const rand = (bytes = 32) => crypto.randomBytes(bytes).toString("hex");

function verifyPKCE(verifier: string, challenge: string, method: string): boolean {
  if (method === "S256") {
    const hash = crypto
      .createHash("sha256")
      .update(verifier)
      .digest("base64url");
    return hash === challenge;
  }
  return verifier === challenge; // plain
}

function handleApiError(error: unknown): string {
  if (error instanceof AxiosError) {
    if (error.response) {
      const status = error.response.status;
      const detail =
        (error.response.data as { error?: { message?: string } })?.error
          ?.message ?? JSON.stringify(error.response.data);
      switch (status) {
        case 401: return "Error: Invalid API key. Check your XAI_API_KEY.";
        case 403: return "Error: Permission denied. Your key may lack image generation access.";
        case 429: return "Error: Rate limit exceeded. Please wait before retrying.";
        case 400: return `Error: Bad request — ${detail}`;
        default:  return `Error: API request failed (HTTP ${status}) — ${detail}`;
      }
    }
    if (error.code === "ECONNABORTED") return "Error: Request timed out. Try again.";
  }
  return `Error: ${error instanceof Error ? error.message : String(error)}`;
}

// ── Enums ─────────────────────────────────────────────────────────────────────
enum AspectRatio {
  SQUARE = "1:1", WIDE_16_9 = "16:9", TALL_9_16 = "9:16",
  STANDARD_4_3 = "4:3", PORTRAIT_3_4 = "3:4", PHOTO_3_2 = "3:2",
  PORTRAIT_2_3 = "2:3", BANNER_2_1 = "2:1", TALL_1_2 = "1:2", AUTO = "auto",
}
enum Resolution { ONE_K = "1k", TWO_K = "2k" }

// ── MCP Server factory ────────────────────────────────────────────────────────
function buildMcpServer(xaiApiKey: string): McpServer {
  const server = new McpServer({ name: "grok-imagine-mcp-server", version: "1.0.0" });

  // ── grok_generate_image ────────────────────────────────────────────────────
  const GenerateImageSchema = z.object({
    prompt: z.string().min(1).max(2000).describe("Text description of the image"),
    n: z.number().int().min(1).max(10).default(1).describe("Number of images (1–10)"),
    aspect_ratio: z.nativeEnum(AspectRatio).default(AspectRatio.AUTO),
    resolution: z.nativeEnum(Resolution).optional(),
    response_format: z.enum(["url", "b64_json"]).default("url"),
  }).strict();

  server.registerTool("grok_generate_image", {
    title: "Generate Image with Grok",
    description: "Generate images from a text prompt using xAI's Grok image model.",
    inputSchema: GenerateImageSchema,
  }, async (params) => {
    try {
      const body: Record<string, unknown> = {
        model: DEFAULT_MODEL,
        prompt: params.prompt,
        n: params.n,
        aspect_ratio: params.aspect_ratio,
        response_format: params.response_format,
      };
      if (params.resolution) body.resolution = params.resolution;

      const response = await axios.post(`${XAI_API_BASE}/images/generations`, body, {
        timeout: 120_000,
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${xaiApiKey}` },
      });

      const data = response.data as { data: Array<{ url?: string; b64_json?: string }> };
      const images = data.data.map((img, i) => ({ index: i, ...img }));
      const result = { images, model: DEFAULT_MODEL, count: images.length };

      return {
        content: [{ type: "text" as const, text: JSON.stringify(result, null, 2) }],
        structuredContent: result,
      };
    } catch (error) {
      return { isError: true, content: [{ type: "text" as const, text: handleApiError(error) }] };
    }
  });

  // ── grok_edit_image ────────────────────────────────────────────────────────
  const EditImageSchema = z.object({
    prompt: z.string().min(1).max(2000).describe("Edit instruction"),
    image_url: z.string().min(1).describe("Public URL or base64 data URI"),
    aspect_ratio: z.nativeEnum(AspectRatio).optional(),
    response_format: z.enum(["url", "b64_json"]).default("url"),
  }).strict();

  server.registerTool("grok_edit_image", {
    title: "Edit Image with Grok",
    description: "Edit an existing image with a text instruction using xAI's Grok model.",
    inputSchema: EditImageSchema,
  }, async (params) => {
    try {
      const body: Record<string, unknown> = {
        model: DEFAULT_MODEL,
        prompt: params.prompt,
        image: { url: params.image_url, type: "image_url" },
        response_format: params.response_format,
      };
      if (params.aspect_ratio) body.aspect_ratio = params.aspect_ratio;

      const response = await axios.post(`${XAI_API_BASE}/images/edits`, body, {
        timeout: 120_000,
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${xaiApiKey}` },
      });

      const data = response.data as { data: Array<{ url?: string; b64_json?: string }> };
      const img = data.data[0];
      const result = { image: img, model: DEFAULT_MODEL };

      return {
        content: [{ type: "text" as const, text: JSON.stringify(result, null, 2) }],
        structuredContent: result,
      };
    } catch (error) {
      return { isError: true, content: [{ type: "text" as const, text: handleApiError(error) }] };
    }
  });

  return server;
}

// ── Express App ───────────────────────────────────────────────────────────────
async function main(): Promise<void> {
  const port = parseInt(process.env.PORT ?? "3000", 10);
  const baseUrl = (process.env.BASE_URL ?? `http://localhost:${port}`).replace(/\/$/, "");
  const staticXaiKey = process.env.XAI_API_KEY; // optional single-tenant shortcut

  const app = express();
  app.use(express.json());
  app.use(express.urlencoded({ extended: true }));

  // ── Health ─────────────────────────────────────────────────────────────────
  app.get("/health", (_req, res) => res.json({ status: "ok" }));

  // ── OAuth 2.1 Authorization Server Metadata (RFC 8414) ─────────────────────
  app.get("/.well-known/oauth-authorization-server", (_req, res) => {
    res.json({
      issuer: baseUrl,
      authorization_endpoint: `${baseUrl}/oauth/authorize`,
      token_endpoint: `${baseUrl}/oauth/token`,
      registration_endpoint: `${baseUrl}/oauth/register`,
      response_types_supported: ["code"],
      grant_types_supported: ["authorization_code"],
      code_challenge_methods_supported: ["S256", "plain"],
      token_endpoint_auth_methods_supported: ["client_secret_post", "none"],
    });
  });

  // Also serve under the MCP-spec path
  app.get("/.well-known/mcp", (_req, res) => {
    res.json({ mcp_endpoint: `${baseUrl}/mcp` });
  });

  // ── Dynamic Client Registration (RFC 7591) ─────────────────────────────────
  app.post("/oauth/register", (req, res) => {
    const { redirect_uris, client_name } = req.body as {
      redirect_uris?: string[];
      client_name?: string;
    };

    if (!redirect_uris?.length) {
      res.status(400).json({ error: "invalid_client_metadata", error_description: "redirect_uris required" });
      return;
    }

    const client_id = rand(16);
    const client_secret = rand(32);
    const client: OAuthClient = { client_id, client_secret, redirect_uris, client_name };
    oauthClients.set(client_id, client);

    res.status(201).json({
      client_id,
      client_secret,
      redirect_uris,
      client_name,
      grant_types: ["authorization_code"],
      response_types: ["code"],
      token_endpoint_auth_method: "client_secret_post",
    });
  });

  // ── Authorization Endpoint ─────────────────────────────────────────────────
  app.get("/oauth/authorize", (req, res) => {
    const { client_id, redirect_uri, state, code_challenge, code_challenge_method, response_type } =
      req.query as Record<string, string>;

    if (response_type !== "code") {
      res.status(400).send("unsupported_response_type");
      return;
    }

    const client = oauthClients.get(client_id);
    if (!client) {
      res.status(400).send("unknown client_id");
      return;
    }
    if (!client.redirect_uris.includes(redirect_uri)) {
      res.status(400).send("redirect_uri mismatch");
      return;
    }

    // If a static key is configured, skip the form entirely
    if (staticXaiKey) {
      const code = rand();
      authCodes.set(code, {
        client_id, redirect_uri,
        xai_api_key: staticXaiKey,
        expires_at: Date.now() + CODE_TTL_MS,
        code_challenge, code_challenge_method,
      });
      const dest = new URL(redirect_uri);
      dest.searchParams.set("code", code);
      if (state) dest.searchParams.set("state", state);
      res.redirect(dest.toString());
      return;
    }

    // Show key-entry form
    const stateParam = state ? `&state=${encodeURIComponent(state)}` : "";
    const ccParam = code_challenge ? `&code_challenge=${encodeURIComponent(code_challenge)}&code_challenge_method=${encodeURIComponent(code_challenge_method ?? "plain")}` : "";

    res.send(`<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Connect Grok to Claude</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 480px; margin: 80px auto; padding: 0 24px; color: #1a1a1a; }
    h1 { font-size: 1.4rem; margin-bottom: 8px; }
    p { color: #555; font-size: 0.9rem; margin-bottom: 24px; }
    label { display: block; font-weight: 600; margin-bottom: 6px; }
    input[type=password] { width: 100%; padding: 10px 12px; border: 1px solid #ccc; border-radius: 8px; font-size: 1rem; box-sizing: border-box; }
    button { margin-top: 16px; width: 100%; padding: 12px; background: #000; color: #fff; border: none; border-radius: 8px; font-size: 1rem; cursor: pointer; }
    button:hover { background: #333; }
    a { color: #0066cc; font-size: 0.85rem; }
  </style>
</head>
<body>
  <h1>Connect xAI Grok to Claude</h1>
  <p>Enter your xAI API key to allow Claude to generate images with Grok.<br>
     Get a key at <a href="https://console.x.ai/" target="_blank">console.x.ai</a>.</p>
  <form method="POST" action="/oauth/authorize/submit">
    <input type="hidden" name="client_id" value="${client_id}">
    <input type="hidden" name="redirect_uri" value="${redirect_uri}">
    <input type="hidden" name="state" value="${state ?? ""}">
    <input type="hidden" name="code_challenge" value="${code_challenge ?? ""}">
    <input type="hidden" name="code_challenge_method" value="${code_challenge_method ?? ""}">
    <label for="key">xAI API Key</label>
    <input type="password" id="key" name="xai_api_key" placeholder="xai-..." required autocomplete="off">
    <button type="submit">Authorize</button>
  </form>
</body>
</html>`);
  });

  app.post("/oauth/authorize/submit", (req, res) => {
    const { client_id, redirect_uri, state, xai_api_key, code_challenge, code_challenge_method } =
      req.body as Record<string, string>;

    if (!xai_api_key?.startsWith("xai-")) {
      res.status(400).send("Invalid API key format — must start with 'xai-'");
      return;
    }

    const client = oauthClients.get(client_id);
    if (!client || !client.redirect_uris.includes(redirect_uri)) {
      res.status(400).send("Invalid client or redirect_uri");
      return;
    }

    const code = rand();
    authCodes.set(code, {
      client_id, redirect_uri, xai_api_key,
      expires_at: Date.now() + CODE_TTL_MS,
      code_challenge: code_challenge || undefined,
      code_challenge_method: code_challenge_method || undefined,
    });

    const dest = new URL(redirect_uri);
    dest.searchParams.set("code", code);
    if (state) dest.searchParams.set("state", state);
    res.redirect(dest.toString());
  });

  // ── Token Endpoint ─────────────────────────────────────────────────────────
  app.post("/oauth/token", (req, res) => {
    const { grant_type, code, redirect_uri, client_id, code_verifier } =
      req.body as Record<string, string>;

    if (grant_type !== "authorization_code") {
      res.status(400).json({ error: "unsupported_grant_type" });
      return;
    }

    const entry = authCodes.get(code);
    if (!entry) {
      res.status(400).json({ error: "invalid_grant", error_description: "Unknown or expired code" });
      return;
    }
    if (Date.now() > entry.expires_at) {
      authCodes.delete(code);
      res.status(400).json({ error: "invalid_grant", error_description: "Code expired" });
      return;
    }
    if (entry.client_id !== client_id || entry.redirect_uri !== redirect_uri) {
      res.status(400).json({ error: "invalid_grant", error_description: "client_id or redirect_uri mismatch" });
      return;
    }

    // Verify PKCE if challenge was stored
    if (entry.code_challenge) {
      if (!code_verifier) {
        res.status(400).json({ error: "invalid_grant", error_description: "code_verifier required" });
        return;
      }
      if (!verifyPKCE(code_verifier, entry.code_challenge, entry.code_challenge_method ?? "plain")) {
        res.status(400).json({ error: "invalid_grant", error_description: "PKCE verification failed" });
        return;
      }
    }

    authCodes.delete(code);
    const access_token = rand();
    accessTokens.set(access_token, { xai_api_key: entry.xai_api_key, client_id });

    res.json({
      access_token,
      token_type: "Bearer",
      scope: "mcp",
    });
  });

  // ── MCP Endpoint ───────────────────────────────────────────────────────────
  app.post("/mcp", async (req: Request, res: Response) => {
    // Resolve the XAI key: from bearer token (OAuth flow) or env (single-tenant)
    let xaiApiKey: string | undefined;

    const authHeader = req.headers.authorization ?? "";
    if (authHeader.startsWith("Bearer ")) {
      const token = authHeader.slice(7);
      const tokenEntry = accessTokens.get(token);
      if (tokenEntry) {
        xaiApiKey = tokenEntry.xai_api_key;
      } else if (staticXaiKey && token === staticXaiKey) {
        // Legacy: direct API key passed as bearer
        xaiApiKey = staticXaiKey;
      }
    } else if (staticXaiKey) {
      xaiApiKey = staticXaiKey;
    }

    if (!xaiApiKey) {
      res.status(401).json({ error: "Unauthorized", error_description: "Valid Bearer token required" });
      return;
    }

    const server = buildMcpServer(xaiApiKey);
    const transport = new StreamableHTTPServerTransport({
      sessionIdGenerator: undefined,
      enableJsonResponse: true,
    });
    res.on("close", () => transport.close());
    await server.connect(transport);
    await transport.handleRequest(req, res, req.body);
  });

  app.listen(port, () => {
    process.stderr.write(`grok-imagine-mcp-server on ${baseUrl}/mcp\n`);
    process.stderr.write(`OAuth metadata: ${baseUrl}/.well-known/oauth-authorization-server\n`);
  });
}

main().catch((err: unknown) => {
  process.stderr.write(`Server error: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
});
