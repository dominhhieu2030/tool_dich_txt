import express from 'express';
import path from 'path';
import dotenv from 'dotenv';
import { createServer as createViteServer } from 'vite';

dotenv.config();

const COARENA_API_BASE = 'https://coarena.ai/api/v1';

const PROVIDER_LABELS: Record<string, string> = {
  google: 'Google',
  anthropic: 'Anthropic',
  openai: 'OpenAI',
  deepseek: 'DeepSeek',
  xai: 'xAI',
  qwen: 'Qwen',
  'moonshot-ai': 'Moonshot AI',
  'z-ai': 'Z.ai',
  minimax: 'MiniMax',
  xiaomi: 'Xiaomi',
  tencent: 'Tencent',
};

function formatProviderName(ownedBy?: string): string {
  if (!ownedBy) return 'CoArena Models';
  const key = ownedBy.toLowerCase();
  return PROVIDER_LABELS[key] || ownedBy.charAt(0).toUpperCase() + ownedBy.slice(1);
}

function extractChoiceText(data: any): string {
  const content = data?.choices?.[0]?.message?.content;
  if (typeof content === 'string') {
    return content;
  }
  if (Array.isArray(content)) {
    return content
      .map((part: any) => (typeof part === 'string' ? part : part?.text || ''))
      .join('');
  }
  if (typeof data?.output_text === 'string') {
    return data.output_text;
  }
  return '';
}

function buildCoarenaErrorMessage(status: number, rawBody: any, fallbackMessage?: string) {
  const apiErrMsg =
    rawBody?.error?.message ||
    (typeof rawBody?.error === 'string' ? rawBody.error : '') ||
    rawBody?.message ||
    fallbackMessage ||
    `HTTP ${status}`;

  const errorDetailsStr = `${apiErrMsg} ${JSON.stringify(rawBody || '')}`;
  const lower = errorDetailsStr.toLowerCase();

  const isPermissionDenied =
    status === 401 ||
    status === 403 ||
    lower.includes('401') ||
    lower.includes('403') ||
    lower.includes('unauthorized') ||
    lower.includes('invalid api key') ||
    lower.includes('invalid_api_key') ||
    lower.includes('permission_denied') ||
    lower.includes('denied access') ||
    lower.includes('revoked');

  const isHighDemand =
    status === 502 ||
    status === 503 ||
    status === 504 ||
    lower.includes('503') ||
    lower.includes('high demand') ||
    lower.includes('overloaded') ||
    lower.includes('unavailable') ||
    lower.includes('bad gateway') ||
    lower.includes('gateway timeout');

  const isDailyQuotaExceeded =
    lower.includes('daily') ||
    lower.includes('per day') ||
    lower.includes('today') ||
    lower.includes('spend') ||
    lower.includes('$5') ||
    lower.includes('insufficient_quota') ||
    lower.includes('budget');

  const isRateLimit =
    !isDailyQuotaExceeded &&
    (status === 429 ||
      lower.includes('429') ||
      lower.includes('rate limit') ||
      lower.includes('rate_limit') ||
      lower.includes('too many requests') ||
      lower.includes('requests per minute') ||
      lower.includes('concurrency') ||
      lower.includes('at once') ||
      lower.includes('resource_exhausted'));

  let retryAfterSeconds = 15;
  const matchSeconds =
    lower.match(/retry in ([0-9.]+)s/) ||
    lower.match(/retry-after["']?\s*:\s*["']?(\d+)/) ||
    lower.match(/retrydelay"?\s*:\s*"?(\d+)s/);
  if (matchSeconds && matchSeconds[1]) {
    retryAfterSeconds = Math.max(2, Math.ceil(parseFloat(matchSeconds[1])));
  }

  const isSafetyBlock =
    lower.includes('content_filter') ||
    lower.includes('safety') ||
    lower.includes('refused') ||
    lower.includes('moderation');

  let userFacingMessage = apiErrMsg || 'Có lỗi xảy ra khi gọi CoArena API';
  if (isSafetyBlock) {
    userFacingMessage =
      'Nội dung cụm này bị bộ lọc kiểm duyệt của Model chặn do chứa cảnh bạo lực, nhạy cảm hoặc từ ngữ nhạy cảm.';
  } else if (isPermissionDenied) {
    userFacingMessage =
      'API Key CoArena không hợp lệ hoặc bị từ chối truy cập (401/403). Vui lòng kiểm tra hoặc đổi sang API Key khác.';
  } else if (isDailyQuotaExceeded) {
    userFacingMessage =
      'API Key đã đạt giới hạn sử dụng ngày ($5/ngày hoặc giới hạn request/ngày trên CoArena). Vui lòng dùng Key khác.';
  } else if (isHighDemand) {
    userFacingMessage =
      'Máy chủ CoArena hoặc model đang tạm thời quá tải (503). Đang chuyển sang API Key khác hoặc thử lại sau.';
  } else if (isRateLimit) {
    userFacingMessage = `API Key chạm giới hạn tốc độ gọi (30 req/phút hoặc 2 luồng đồng thời). Cần chờ ${retryAfterSeconds}s hoặc chuyển sang Key tiếp theo.`;
  }

  return {
    statusCode: status >= 400 && status < 600 ? status : 500,
    userFacingMessage,
    isSafetyBlock,
    isPermissionDenied,
    isKeyBlocked: isPermissionDenied,
    isHighDemand,
    isQuotaExceeded: isDailyQuotaExceeded,
    isDailyQuotaExceeded,
    isRateLimit,
    retryAfterSeconds: isRateLimit ? retryAfterSeconds : undefined,
    rawMessage: apiErrMsg,
  };
}

async function callCoarenaChatCompletion(params: {
  apiKey: string;
  model: string;
  prompt: string;
  responseMimeType?: string;
  maxTokens?: number;
}): Promise<{ text: string; id?: string; usage?: any }> {
  const { apiKey, model, prompt, responseMimeType, maxTokens } = params;

  const makePayload = (useJsonFormat: boolean) => {
    const body: Record<string, any> = {
      model,
      messages: [{ role: 'user', content: prompt }],
    };
    if (typeof maxTokens === 'number') {
      body.max_tokens = maxTokens;
    }
    if (useJsonFormat && responseMimeType === 'application/json') {
      body.response_format = { type: 'json_object' };
    }
    return body;
  };

  let useJsonFormat = responseMimeType === 'application/json';
  let lastError: any = null;

  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const response = await fetch(`${COARENA_API_BASE}/chat/completions`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(makePayload(useJsonFormat)),
      });

      const rawText = await response.text();
      let parsedBody: any = null;
      try {
        parsedBody = rawText ? JSON.parse(rawText) : {};
      } catch {
        parsedBody = { message: rawText };
      }

      if (!response.ok) {
        // Some models might reject response_format parameter; retry once without it
        if (
          response.status === 400 &&
          useJsonFormat &&
          JSON.stringify(parsedBody).toLowerCase().includes('response_format')
        ) {
          useJsonFormat = false;
          continue;
        }

        const classified = buildCoarenaErrorMessage(response.status, parsedBody);

        // Fail fast on auth errors or daily limit so caller can rotate API key immediately
        if (classified.isPermissionDenied || classified.isDailyQuotaExceeded) {
          const err: any = new Error(classified.userFacingMessage);
          err.status = classified.statusCode;
          err.classified = classified;
          throw err;
        }

        // Retry transient 502/503/504
        if (classified.isHighDemand && attempt < 2) {
          await new Promise((r) => setTimeout(r, 1500 + attempt * 1200));
          continue;
        }

        // Brief retry once on transient 429 concurrency/RPM
        if (classified.isRateLimit && attempt < 1) {
          await new Promise((r) => setTimeout(r, 2000));
          continue;
        }

        const err: any = new Error(classified.userFacingMessage);
        err.status = classified.statusCode;
        err.classified = classified;
        throw err;
      }

      const finishReason = parsedBody?.choices?.[0]?.finish_reason;
      if (finishReason === 'content_filter') {
        const classified = buildCoarenaErrorMessage(400, {
          error: { message: 'content_filter safety block' },
        });
        const err: any = new Error(classified.userFacingMessage);
        err.status = 400;
        err.classified = classified;
        throw err;
      }

      const text = extractChoiceText(parsedBody);
      return {
        text,
        id: parsedBody?.id,
        usage: parsedBody?.usage,
      };
    } catch (err: any) {
      lastError = err;
      if (err?.classified?.isPermissionDenied || err?.classified?.isDailyQuotaExceeded) {
        throw err;
      }
      if (attempt < 2 && !err?.classified) {
        await new Promise((r) => setTimeout(r, 1200));
        continue;
      }
      throw err;
    }
  }

  throw lastError || new Error('Không thể kết nối đến CoArena API');
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json({ limit: '50mb' }));
  app.use(express.urlencoded({ extended: true, limit: '50mb' }));

  // API Health Check
  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', provider: 'coarena', serverTime: new Date().toISOString() });
  });

  // Fetch available models from CoArena (no API key required per https://coarena.ai/docs#models)
  app.get('/api/coarena/models', async (_req, res) => {
    try {
      const response = await fetch(`${COARENA_API_BASE}/models`, {
        method: 'GET',
        headers: {
          Accept: 'application/json',
        },
      });

      if (!response.ok) {
        const errText = await response.text();
        return res.status(response.status).json({
          success: false,
          error: `Không thể tải danh sách model từ CoArena (HTTP ${response.status}): ${errText}`,
        });
      }

      const payload: any = await response.json();
      const rawModels: any[] = Array.isArray(payload?.data) ? payload.data : [];

      const models = rawModels
        .filter((m) => m && m.id && m.lifecycle !== 'retired')
        .map((m) => ({
          id: String(m.id),
          name: String(m.display_name || m.id),
          modelCode: String(m.id),
          dailyLimit: 500,
          category: formatProviderName(m.owned_by),
          description: m.description ? String(m.description) : undefined,
          ownedBy: m.owned_by ? String(m.owned_by) : undefined,
          contextLength: typeof m.context_length === 'number' ? m.context_length : undefined,
          maxTokens: typeof m.max_tokens === 'number' ? m.max_tokens : undefined,
        }));

      return res.json({
        success: true,
        models,
        total: models.length,
      });
    } catch (error: any) {
      console.error('CoArena Models Error:', error);
      return res.status(502).json({
        success: false,
        error: error?.message || 'Không thể kết nối đến CoArena để lấy danh sách model.',
      });
    }
  });

  // CoArena Chat Completions Proxy (keeps /api/gemini/generate path for compatibility)
  app.post('/api/gemini/generate', async (req, res) => {
    try {
      const { prompt, model = 'gemini-3-8-flash', apiKey, responseMimeType } = req.body;

      if (!prompt || typeof prompt !== 'string') {
        return res.status(400).json({ error: 'Prompt is required and must be a string' });
      }

      const activeApiKey =
        apiKey && typeof apiKey === 'string' && apiKey.trim().length > 0
          ? apiKey.trim()
          : process.env.COARENA_API_KEY || process.env.GEMINI_API_KEY;

      if (!activeApiKey) {
        return res.status(400).json({
          error: 'Vui lòng cung cấp ít nhất 1 API Key CoArena hợp lệ hoặc cấu hình COARENA_API_KEY.',
        });
      }

      const primaryModel = String(model || 'gemini-3-8-flash').trim();
      const result = await callCoarenaChatCompletion({
        apiKey: activeApiKey,
        model: primaryModel,
        prompt,
        responseMimeType,
      });

      return res.json({
        success: true,
        text: result.text,
        id: result.id,
        usage: result.usage,
      });
    } catch (error: any) {
      console.error('CoArena API Error:', error);
      if (error?.classified) {
        const c = error.classified;
        return res.status(c.statusCode).json({
          error: c.userFacingMessage,
          isSafetyBlock: c.isSafetyBlock,
          isPermissionDenied: c.isPermissionDenied,
          isKeyBlocked: c.isKeyBlocked,
          isHighDemand: c.isHighDemand,
          isQuotaExceeded: c.isQuotaExceeded,
          isDailyQuotaExceeded: c.isDailyQuotaExceeded,
          isRateLimit: c.isRateLimit,
          retryAfterSeconds: c.retryAfterSeconds,
          rawMessage: c.rawMessage,
        });
      }

      const classified = buildCoarenaErrorMessage(
        error?.status || error?.statusCode || 500,
        { error: { message: error?.message } },
        error?.message
      );
      return res.status(classified.statusCode).json({
        error: classified.userFacingMessage,
        isSafetyBlock: classified.isSafetyBlock,
        isPermissionDenied: classified.isPermissionDenied,
        isKeyBlocked: classified.isKeyBlocked,
        isHighDemand: classified.isHighDemand,
        isQuotaExceeded: classified.isQuotaExceeded,
        isDailyQuotaExceeded: classified.isDailyQuotaExceeded,
        isRateLimit: classified.isRateLimit,
        retryAfterSeconds: classified.retryAfterSeconds,
        rawMessage: classified.rawMessage,
      });
    }
  });

  // Verify CoArena API Key & optionally retrieve key limits
  app.post('/api/gemini/verify-key', async (req, res) => {
    try {
      const { apiKey, model = 'gemini-3-8-flash' } = req.body;
      if (!apiKey || typeof apiKey !== 'string' || apiKey.trim().length === 0) {
        return res.status(400).json({ error: 'API Key là bắt buộc.' });
      }

      const trimmedKey = apiKey.trim();
      const targetModel = String(model || 'gemini-3-8-flash').trim();

      const result = await callCoarenaChatCompletion({
        apiKey: trimmedKey,
        model: targetModel,
        prompt: 'Ping. Reply with OK only.',
        maxTokens: 16,
      });

      // Best-effort check of CoArena limits endpoint (/api/v1/limits)
      let limitsInfo: any = undefined;
      try {
        const limitsResp = await fetch(`${COARENA_API_BASE}/limits`, {
          method: 'GET',
          headers: {
            Authorization: `Bearer ${trimmedKey}`,
          },
        });
        if (limitsResp.ok) {
          limitsInfo = await limitsResp.json();
        }
      } catch {
        // Ignore if limits endpoint is unavailable or scope-restricted
      }

      return res.json({
        success: true,
        text: result.text || 'OK',
        limits: limitsInfo,
      });
    } catch (err: any) {
      const msg = (err?.message || '').toLowerCase();
      let friendlyError = err?.classified?.userFacingMessage || err?.message || 'Key không hợp lệ hoặc hết quota';
      if (msg.includes('401') || msg.includes('403') || msg.includes('unauthorized')) {
        friendlyError = 'API Key CoArena không hợp lệ hoặc bị từ chối truy cập (401/403).';
      } else if (msg.includes('429') || msg.includes('quota') || msg.includes('rate limit')) {
        friendlyError = 'API Key đã chạm giới hạn Quota hoặc Rate Limit trên CoArena.';
      } else if (msg.includes('503') || msg.includes('high demand')) {
        friendlyError = 'Máy chủ CoArena đang quá tải tạm thời (503). Key vẫn hợp lệ, vui lòng thử lại sau.';
      }

      return res.status(400).json({
        success: false,
        error: friendlyError,
      });
    }
  });

  // Vite middleware for development
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
});
