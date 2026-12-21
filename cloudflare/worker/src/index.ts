export interface Env {
  QUANT_KV?: KVNamespace;
  GITHUB_REPO?: string;
  GITHUB_TOKEN?: string;
}

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
  "Content-Type": "application/json; charset=utf-8",
};

const ALLOWED_KEYS: Record<string, string> = {
  "/api/predictions": "predictions_live.json",
  "/api/odds": "odds_timeseries.json",
  "/api/bias": "intraday_bias.json",
  "/api/backtest": "backtest_report.json",
};

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { headers: CORS_HEADERS });
    }
    const url = new URL(request.url);
    const kvKey = ALLOWED_KEYS[url.pathname];
    if (!kvKey) {
      return new Response(JSON.stringify({ status: "ok", endpoints: Object.keys(ALLOWED_KEYS) }), {
        headers: CORS_HEADERS,
      });
    }
    if (env.QUANT_KV) {
      const cached = await env.QUANT_KV.get(kvKey);
      if (cached) {
        return new Response(cached, { headers: { ...CORS_HEADERS, "Cache-Control": "public, max-age=30" } });
      }
    }
    return new Response(JSON.stringify({ error: `Artifact ${kvKey} not yet populated in KV.` }), {
      status: 404,
      headers: CORS_HEADERS,
    });
  },

  async scheduled(_controller: ScheduledController, env: Env): Promise<void> {
    if (!env.GITHUB_REPO || !env.GITHUB_TOKEN) return;
    await fetch(
      `https://api.github.com/repos/${env.GITHUB_REPO}/actions/workflows/02_intraday_live_loop.yml/dispatches`,
      {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.GITHUB_TOKEN}`,
          Accept: "application/vnd.github+json",
          "User-Agent": "hkjc-quant-worker",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ ref: "main" }),
      }
    );
  },
};
