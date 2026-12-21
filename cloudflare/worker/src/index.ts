export interface Env {
  QUANT_KV?: KVNamespace;
  GITHUB_REPO?: string;
  GITHUB_TOKEN?: string;
  TRIGGER_PASSCODE?: string;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, X-Trigger-Passcode",
  "Content-Type": "application/json; charset=utf-8",
};

const ALLOWED_KEYS: Record<string, string> = {
  "/api/predictions": "predictions_live.json",
  "/api/odds": "odds_timeseries.json",
  "/api/bias": "intraday_bias.json",
  "/api/backtest": "backtest_report.json",
};

async function dispatchLiveLoop(env: Env, raceDate?: string): Promise<Response> {
  if (!env.GITHUB_REPO || !env.GITHUB_TOKEN) {
    return new Response(
      JSON.stringify({ ok: false, error: "Worker secrets GITHUB_REPO / GITHUB_TOKEN not configured." }),
      { status: 500, headers: CORS_HEADERS }
    );
  }
  const inputs: Record<string, string> = {};
  if (raceDate) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(raceDate)) {
      return new Response(
        JSON.stringify({ ok: false, error: "Invalid race_date format. Expected YYYY-MM-DD." }),
        { status: 400, headers: CORS_HEADERS }
      );
    }
    inputs.race_date = raceDate;
  }

  const ghRes = await fetch(
    `https://api.github.com/repos/${env.GITHUB_REPO}/actions/workflows/02_intraday_live_loop.yml/dispatches`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_TOKEN}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "hkjc-quant-worker",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ ref: "main", inputs }),
    }
  );

  if (!ghRes.ok) {
    const errText = await ghRes.text();
    return new Response(
      JSON.stringify({ ok: false, error: `GitHub API ${ghRes.status}: ${errText}` }),
      { status: 502, headers: CORS_HEADERS }
    );
  }

  return new Response(
    JSON.stringify({
      ok: true,
      race_date: raceDate || "TODAY_HKT",
      message: "Dispatched 02_intraday_live_loop.yml",
    }),
    { status: 202, headers: CORS_HEADERS }
  );
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { headers: CORS_HEADERS });
    }

    const url = new URL(request.url);

    // Trigger GitHub Actions 02_intraday_live_loop.yml securely from web app
    if (request.method === "POST" && url.pathname === "/api/trigger-02") {
      let body: { race_date?: string; passcode?: string } = {};
      try {
        body = (await request.json()) as { race_date?: string; passcode?: string };
      } catch {
        body = {};
      }
      if (env.TRIGGER_PASSCODE) {
        const provided = body.passcode || request.headers.get("X-Trigger-Passcode") || "";
        if (provided !== env.TRIGGER_PASSCODE) {
          return new Response(
            JSON.stringify({ ok: false, error: "Invalid passcode." }),
            { status: 401, headers: CORS_HEADERS }
          );
        }
      }
      return dispatchLiveLoop(env, body.race_date);
    }

    const kvKey = ALLOWED_KEYS[url.pathname];
    if (!kvKey) {
      return new Response(
        JSON.stringify({
          status: "ok",
          endpoints: [...Object.keys(ALLOWED_KEYS), "POST /api/trigger-02"],
        }),
        { headers: CORS_HEADERS }
      );
    }
    if (env.QUANT_KV) {
      const cached = await env.QUANT_KV.get(kvKey);
      if (cached) {
        return new Response(cached, {
          headers: { ...CORS_HEADERS, "Cache-Control": "public, max-age=30" },
        });
      }
    }
    return new Response(
      JSON.stringify({ error: `Artifact ${kvKey} not yet populated in KV.` }),
      { status: 404, headers: CORS_HEADERS }
    );
  },

  async scheduled(_controller: ScheduledController, env: Env): Promise<void> {
    await dispatchLiveLoop(env);
  },
};
