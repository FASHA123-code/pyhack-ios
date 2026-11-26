import 'dotenv/config';
import fs from 'fs';
import path from 'path';
import express, { type NextFunction, type Request, type Response } from 'express';
import { createServer as createViteServer } from 'vite';
import { GoogleGenAI, Type } from '@google/genai';

const PORT = 3000;
const isProduction = process.env.NODE_ENV === 'production';

interface DeviceTelemetryInput {
  userAgent?: string;
  platform?: string;
  maxTouchPoints?: number;
  screenWidth?: number;
  screenHeight?: number;
  dpr?: number;
  hz?: number;
  isP3?: boolean;
  hardwareConcurrency?: number;
  deviceMemory?: number;
  webglRenderer?: string | null;
  webgpuDesc?: string | null;
  uaDataHints?: {
    model?: string;
    platform?: string;
    platformVersion?: string;
    architecture?: string;
    bitness?: string;
  };
}

interface VerifiedDeviceResponse {
  deviceName: string;
  modelId: string;
  systemVersion: string;
  architecture: string;
  processor: string;
  display?: string;
  platformType: 'iOS' | 'iPadOS' | 'Android' | 'Desktop';
  recommendedDpi: number;
}

interface CacheEntry {
  data: VerifiedDeviceResponse;
  expiresAt: number;
}

const detectionCache = new Map<string, CacheEntry>();
const CACHE_TTL_MS = 10 * 60 * 1000;
const MAX_CACHE_ENTRIES = 200;

function stripQuotes(val: unknown): string {
  if (typeof val !== 'string') return '';
  return val.trim().replace(/^"+|"+$/g, '');
}

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function sanitizeString(value: unknown, maxLen = 240): string {
  if (typeof value !== 'string') return '';
  return value.replace(/[\r\n\t]+/g, ' ').trim().slice(0, maxLen);
}

function sanitizeNumber(value: unknown, fallback = 0): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  return fallback;
}

function normalizeSingleDeviceName(name: string): string {
  const cleaned = sanitizeString(name, 120);
  if (!cleaned) return 'Unknown Device';
  // Strip any accidental slash-separated alternatives or trailing parenthetical codes
  const firstPart = cleaned.split(/\s*\/\s*/)[0]?.trim() || cleaned;
  return firstPart;
}

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '32kb' }));

  // Advertise Client Hints so Android Chrome / Edge provide hardware model & OS version headers
  app.use((_req: Request, res: Response, next: NextFunction) => {
    res.setHeader(
      'Accept-CH',
      'Sec-CH-UA-Model, Sec-CH-UA-Platform, Sec-CH-UA-Platform-Version, Sec-CH-UA-Arch, Sec-CH-UA-Bitness'
    );
    res.setHeader(
      'Critical-CH',
      'Sec-CH-UA-Model, Sec-CH-UA-Platform, Sec-CH-UA-Platform-Version'
    );
    next();
  });

  app.get('/api/health', (_req: Request, res: Response) => {
    const keyConfigured = Boolean(getGeminiClient());
    res.json({ ok: true, apiKeyConfigured: keyConfigured });
  });

  app.post('/api/detect-device', async (req: Request, res: Response) => {
    const body = (req.body ?? {}) as DeviceTelemetryInput;

    const headerHints = {
      userAgent: sanitizeString(req.headers['user-agent'], 400),
      model: stripQuotes(req.headers['sec-ch-ua-model']),
      platform: stripQuotes(req.headers['sec-ch-ua-platform']),
      platformVersion: stripQuotes(req.headers['sec-ch-ua-platform-version']),
      arch: stripQuotes(req.headers['sec-ch-ua-arch']),
      bitness: stripQuotes(req.headers['sec-ch-ua-bitness']),
    };

    const telemetry = {
      userAgent: sanitizeString(body.userAgent, 400) || headerHints.userAgent,
      platform: sanitizeString(body.platform, 80),
      maxTouchPoints: sanitizeNumber(body.maxTouchPoints, 0),
      screenWidth: sanitizeNumber(body.screenWidth, 0),
      screenHeight: sanitizeNumber(body.screenHeight, 0),
      dpr: sanitizeNumber(body.dpr, 1),
      hz: sanitizeNumber(body.hz, 60),
      isP3: Boolean(body.isP3),
      hardwareConcurrency: sanitizeNumber(body.hardwareConcurrency, 0),
      deviceMemory: sanitizeNumber(body.deviceMemory, 0),
      webglRenderer: sanitizeString(body.webglRenderer, 200),
      webgpuDesc: sanitizeString(body.webgpuDesc, 200),
      uaDataHints: {
        model: sanitizeString(body.uaDataHints?.model, 100) || headerHints.model,
        platform: sanitizeString(body.uaDataHints?.platform, 60) || headerHints.platform,
        platformVersion:
          sanitizeString(body.uaDataHints?.platformVersion, 60) || headerHints.platformVersion,
        architecture: sanitizeString(body.uaDataHints?.architecture, 40) || headerHints.arch,
        bitness: sanitizeString(body.uaDataHints?.bitness, 20) || headerHints.bitness,
      },
    };

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        ok: false,
        apiKeyConfigured: false,
        error: 'GEMINI_API_KEY is not configured. Add it in Settings > Secrets.',
        serverHints: headerHints,
      });
      return;
    }

    const cacheKey = JSON.stringify([
      telemetry.userAgent,
      telemetry.screenWidth,
      telemetry.screenHeight,
      telemetry.dpr,
      telemetry.hz,
      telemetry.webglRenderer,
      telemetry.webgpuDesc,
      telemetry.uaDataHints.model,
      telemetry.uaDataHints.platform,
      telemetry.uaDataHints.platformVersion,
    ]);

    const cached = detectionCache.get(cacheKey);
    if (cached && cached.expiresAt > Date.now()) {
      res.json({
        ok: true,
        apiKeyConfigured: true,
        source: 'gemini-server-cache',
        device: cached.data,
        serverHints: headerHints,
      });
      return;
    }

    try {
      const prompt = [
        'Identify the EXACT SINGLE device hardware, OS, processor, and display from the browser + HTTP Client Hint telemetry below.',
        'STRICT RULES:',
        '1. "deviceName" MUST be EXACTLY ONE single marketing device name with ZERO slashes (/), ZERO "or", and ZERO extra parenthetical model codes (for example: "iPhone 15 Pro Max", "Samsung Galaxy S24 Ultra", "Redmi Note 13 Pro", "iPad Pro 11-inch", "MacBook Pro").',
        '2. "modelId" must be a single clean model identifier (e.g. "D84AP", "SM-S928B", "23117RA68G"). Never combine multiple model codes with slashes.',
        '3. For iPhone/iPad: combine logical screen size (min x max), DPR, refresh rate (Hz), iOS version (Version/ overrides frozen iPhone OS 18_x on iOS 26/27+), maxTouchPoints (Safari "Request Desktop Website" sends Macintosh UA with maxTouchPoints > 1 and minScreen <= 480), and WebGL/WebGPU GPU renderer to pick the single most accurate device model.',
        '4. For Android: decode the exact model code from uaDataHints.model or UA into its exact single marketing name (e.g. SM-S928B -> "Samsung Galaxy S24 Ultra", 23117RA68G -> "Redmi Note 13 Pro", CPH2581 -> "OnePlus 12") and identify its exact SoC processor.',
        '5. For "display": return the clean exact physical panel resolution + size/DPR/gamut/Hz (e.g. "1290x2796px (6.7\\" Super Retina XDR · 120Hz)" or "1080x2400px (412x915 @2.63x · P3 · 120Hz)") without fractional rounding artifacts like 1081x2402.',
        '6. Return recommendedDpi as an integer appropriate for gaming touch sensitivity on that screen.',
        '',
        'Telemetry JSON:',
        JSON.stringify(telemetry),
      ].join('\n');

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: prompt,
        config: {
          systemInstruction:
            'You are a precision mobile hardware & OS classifier. Output strictly valid JSON with EXACTLY ONE accurate deviceName (no slashes, no alternative names) and accurate display resolution.',
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              deviceName: {
                type: Type.STRING,
                description: 'Strictly ONE single marketing device name without slashes or extra alternatives (e.g. iPhone 15 Pro Max, Samsung Galaxy S24 Ultra)',
              },
              modelId: {
                type: Type.STRING,
                description: 'Single hardware model identifier (e.g. SM-S928B, D84AP)',
              },
              systemVersion: {
                type: Type.STRING,
                description: 'Accurate OS name and version (e.g. iOS 18.3.2, Android 15, macOS 15.2)',
              },
              architecture: {
                type: Type.STRING,
                description: 'CPU architecture (e.g. ARM64, x86_64)',
              },
              processor: {
                type: Type.STRING,
                description: 'Exact SoC / GPU / CPU cores summary',
              },
              display: {
                type: Type.STRING,
                description: 'Accurate clean physical display resolution, gamut, and refresh rate',
              },
              platformType: {
                type: Type.STRING,
                description: 'Must be one of: iOS, iPadOS, Android, Desktop',
              },
              recommendedDpi: {
                type: Type.INTEGER,
                description: 'Recommended display/touch DPI integer for the device',
              },
            },
            required: [
              'deviceName',
              'modelId',
              'systemVersion',
              'architecture',
              'processor',
              'display',
              'platformType',
              'recommendedDpi',
            ],
          },
        },
      });

      const rawText = (response.text ?? '').trim();
      const parsed = JSON.parse(rawText) as Partial<VerifiedDeviceResponse>;

      const validPlatform: VerifiedDeviceResponse['platformType'] =
        parsed.platformType === 'iOS' ||
        parsed.platformType === 'iPadOS' ||
        parsed.platformType === 'Android' ||
        parsed.platformType === 'Desktop'
          ? parsed.platformType
          : 'Desktop';

      const verified: VerifiedDeviceResponse = {
        deviceName: normalizeSingleDeviceName(parsed.deviceName || 'Unknown Device'),
        modelId: normalizeSingleDeviceName(parsed.modelId || 'Unknown Model'),
        systemVersion: sanitizeString(parsed.systemVersion, 80) || 'Unknown OS',
        architecture: sanitizeString(parsed.architecture, 40) || 'ARM64',
        processor: sanitizeString(parsed.processor, 140) || 'System Processor',
        display: sanitizeString(parsed.display, 140) || undefined,
        platformType: validPlatform,
        recommendedDpi:
          typeof parsed.recommendedDpi === 'number' &&
          Number.isFinite(parsed.recommendedDpi) &&
          parsed.recommendedDpi >= 96 &&
          parsed.recommendedDpi <= 960
            ? Math.round(parsed.recommendedDpi)
            : Math.round(160 * (telemetry.dpr || 1)),
      };

      if (detectionCache.size >= MAX_CACHE_ENTRIES) {
        const oldestKey = detectionCache.keys().next().value;
        if (oldestKey) detectionCache.delete(oldestKey);
      }
      detectionCache.set(cacheKey, {
        data: verified,
        expiresAt: Date.now() + CACHE_TTL_MS,
      });

      res.json({
        ok: true,
        apiKeyConfigured: true,
        source: 'gemini-server',
        device: verified,
        serverHints: headerHints,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Device classification failed';
      res.status(502).json({
        ok: false,
        apiKeyConfigured: true,
        error: message,
        serverHints: headerHints,
      });
    }
  });

  if (!isProduction) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      const indexFile = path.resolve(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`PYHACK server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
