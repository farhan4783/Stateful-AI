export interface AuraChatOptions {
  message: string;
  sessionId?: string | null;
  preset?: "balanced" | "hype_coach" | "night_listener" | "witty_techie";
  doubleText?: boolean;
  idempotencyKey?: string | null;
  studioOverride?: Record<string, unknown> | null;
}

export interface AuraVoiceTurnOptions {
  message?: string | null;
  audioB64?: string | null;
  sessionId?: string | null;
  ttsProvider?: "elevenlabs" | "cartesia" | "openai" | "browser_web_speech" | null;
}

export class AuraClient {
  baseUrl: string;
  headers: Record<string, string>;
  constructor(opts?: { baseUrl?: string; apiKey?: string | null });
  setToken(token: string): void;
  register(username: string, password: string, trainingConsent?: boolean): Promise<Record<string, any>>;
  login(username: string, password: string): Promise<Record<string, any>>;
  chat(opts: AuraChatOptions): Promise<Record<string, any>>;
  chatStream(opts: AuraChatOptions): AsyncGenerator<{ event: string; data: any }>;
  compare(message: string, preset?: string): Promise<Record<string, any>>;
  judge(userMessage: string, responseText: string): Promise<Record<string, any>>;
  voiceTurn(opts: AuraVoiceTurnOptions): Promise<Record<string, any>>;
  voiceProsody(text: string, sessionId?: string | null): Promise<Record<string, any>>;
  listMemories(): Promise<Array<Record<string, any>>>;
  privacyExport(): Promise<Record<string, any>>;
  privacyDeleteAll(deleteAccount?: boolean): Promise<Record<string, any>>;
  metrics(): Promise<Record<string, any>>;
}
