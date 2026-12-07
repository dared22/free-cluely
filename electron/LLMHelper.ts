import { GoogleGenerativeAI, GenerativeModel } from "@google/generative-ai"
import fs from "fs"
import path from "path"

export type LLMProvider = "ollama" | "gemini" | "openrouter"

export interface OpenRouterModelOption {
  id: string
  name: string
}

export const OPENROUTER_MODELS: OpenRouterModelOption[] = [
  { id: "deepseek/deepseek-v4.1-flash", name: "DeepSeek V4.1 Flash" },
  { id: "qwen/qwen4-max", name: "Qwen 4 Max" }
]

export const DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash"
export const DEFAULT_OPENROUTER_AUDIO_MODEL = "google/gemini-2.5-flash-lite"
export const OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

export interface LLMHelperOptions {
  provider?: LLMProvider
  geminiApiKey?: string
  ollamaModel?: string
  ollamaUrl?: string
  openRouterApiKey?: string
  openRouterModel?: string
  openRouterAudioModel?: string
}

interface OllamaResponse {
  response: string
  done: boolean
}

type OpenRouterContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } }
  | { type: "input_audio"; input_audio: { data: string; format: string } }

interface OpenRouterMessage {
  role: "system" | "user" | "assistant"
  content: string | OpenRouterContentPart[]
}

interface OpenRouterResponse {
  choices?: Array<{
    message?: {
      content?: string | Array<{ type?: string; text?: string }>
    }
  }>
  error?: {
    message?: string
    code?: number | string
  }
}

export class LLMHelper {
  private model: GenerativeModel | null = null
  private readonly systemPrompt = `You are a concise, direct assistant. Focus strictly on giving the direct solution or answer. Do not describe the screenshot or UI, do not restate the question, do not add background context, and do not list filler options or next steps. For coding problems, always format the working code inside a properly indented fenced Markdown code block with the language tag (e.g. \`\`\`python), followed by a brief, clear explanation (2-4 short sentences or bullets) of what the code does and how it works (plus time/space complexity if relevant). For non-coding questions or multiple-choice problems, state the exact answer directly with a 1-2 sentence explanation.`
  private provider: LLMProvider = "gemini"
  private useOllama: boolean = false
  private ollamaModel: string = "llama3.2"
  private ollamaUrl: string = "http://localhost:11434"
  private openRouterApiKey: string = ""
  private openRouterModel: string = DEFAULT_OPENROUTER_MODEL
  private openRouterAudioModel: string = DEFAULT_OPENROUTER_AUDIO_MODEL
  private readonly openRouterUrl: string = OPENROUTER_API_URL

  constructor(
    apiKeyOrOptions?: string | LLMHelperOptions,
    useOllama: boolean = false,
    ollamaModel?: string,
    ollamaUrl?: string
  ) {
    if (typeof apiKeyOrOptions === "object" && apiKeyOrOptions !== null) {
      const opts = apiKeyOrOptions
      this.ollamaUrl = opts.ollamaUrl || "http://localhost:11434"
      this.ollamaModel = opts.ollamaModel || "gemma:latest"
      this.openRouterApiKey = opts.openRouterApiKey || process.env.OPENROUTER_API_KEY || ""
      this.openRouterModel = opts.openRouterModel || process.env.OPENROUTER_MODEL || DEFAULT_OPENROUTER_MODEL
      this.openRouterAudioModel = opts.openRouterAudioModel || process.env.OPENROUTER_AUDIO_MODEL || DEFAULT_OPENROUTER_AUDIO_MODEL

      if (opts.geminiApiKey) {
        const genAI = new GoogleGenerativeAI(opts.geminiApiKey)
        this.model = genAI.getGenerativeModel({ model: "gemini-2.0-flash" })
      }

      const targetProvider: LLMProvider =
        opts.provider ||
        (opts.openRouterApiKey ? "openrouter" : opts.geminiApiKey ? "gemini" : "ollama")

      if (targetProvider === "ollama") {
        this.provider = "ollama"
        this.useOllama = true
        console.log(`[LLMHelper] Using Ollama with model: ${this.ollamaModel}`)
        this.initializeOllamaModel()
      } else if (targetProvider === "openrouter") {
        if (!this.openRouterApiKey) {
          throw new Error("OpenRouter API key is required when using OpenRouter provider")
        }
        this.provider = "openrouter"
        this.useOllama = false
        console.log(`[LLMHelper] Using OpenRouter with model: ${this.openRouterModel}`)
      } else if (this.model) {
        this.provider = "gemini"
        this.useOllama = false
        console.log("[LLMHelper] Using Google Gemini")
      } else {
        throw new Error("Provide GEMINI_API_KEY, OPENROUTER_API_KEY, or enable Ollama mode")
      }
      return
    }

    // Legacy positional constructor support
    const apiKey = typeof apiKeyOrOptions === "string" ? apiKeyOrOptions : undefined
    this.openRouterApiKey = process.env.OPENROUTER_API_KEY || ""
    this.openRouterModel = process.env.OPENROUTER_MODEL || DEFAULT_OPENROUTER_MODEL
    this.openRouterAudioModel = process.env.OPENROUTER_AUDIO_MODEL || DEFAULT_OPENROUTER_AUDIO_MODEL
    this.useOllama = useOllama

    if (useOllama) {
      this.provider = "ollama"
      this.ollamaUrl = ollamaUrl || "http://localhost:11434"
      this.ollamaModel = ollamaModel || "gemma:latest" // Default fallback
      console.log(`[LLMHelper] Using Ollama with model: ${this.ollamaModel}`)

      // Auto-detect and use first available model if specified model doesn't exist
      this.initializeOllamaModel()
    } else if (apiKey) {
      this.provider = "gemini"
      const genAI = new GoogleGenerativeAI(apiKey)
      this.model = genAI.getGenerativeModel({ model: "gemini-2.0-flash" })
      console.log("[LLMHelper] Using Google Gemini")
    } else {
      throw new Error("Either provide Gemini API key, OpenRouter API key, or enable Ollama mode")
    }
  }

  private async fileToGenerativePart(imagePath: string) {
    const imageData = await fs.promises.readFile(imagePath)
    return {
      inlineData: {
        data: imageData.toString("base64"),
        mimeType: this.getImageMimeType(imagePath)
      }
    }
  }

  private getImageMimeType(imagePath: string): string {
    const ext = path.extname(imagePath).toLowerCase()
    switch (ext) {
      case ".jpg":
      case ".jpeg":
        return "image/jpeg"
      case ".webp":
        return "image/webp"
      case ".gif":
        return "image/gif"
      default:
        return "image/png"
    }
  }

  private async fileToImageDataUrl(imagePath: string): Promise<string> {
    const imageData = await fs.promises.readFile(imagePath)
    const mimeType = this.getImageMimeType(imagePath)
    return `data:${mimeType};base64,${imageData.toString("base64")}`
  }

  private getAudioFormat(mimeType?: string, filePath?: string): string {
    if (mimeType) {
      const baseMime = mimeType.split(";")[0].trim().toLowerCase()
      const map: Record<string, string> = {
        "audio/mpeg": "mp3",
        "audio/mp3": "mp3",
        "audio/wav": "wav",
        "audio/x-wav": "wav",
        "audio/wave": "wav",
        "audio/webm": "webm",
        "audio/ogg": "ogg",
        "audio/flac": "flac",
        "audio/mp4": "m4a",
        "audio/m4a": "m4a",
        "audio/aac": "aac"
      }
      if (map[baseMime]) {
        return map[baseMime]
      }
    }
    if (filePath) {
      const ext = path.extname(filePath).toLowerCase().replace(".", "")
      if (ext) return ext
    }
    return "mp3"
  }

  private cleanJsonResponse(text: string): string {
    // Remove markdown code block syntax if present
    let cleaned = text.trim()
    cleaned = cleaned.replace(/^```(?:json)?\r?\n?/, "").replace(/\r?\n?```$/, "")
    cleaned = cleaned.trim()

    // Fallback: extract outermost JSON object if surrounded by extra prose
    if (!cleaned.startsWith("{")) {
      const start = cleaned.indexOf("{")
      const end = cleaned.lastIndexOf("}")
      if (start !== -1 && end > start) {
        cleaned = cleaned.slice(start, end + 1)
      }
    }
    return cleaned
  }

  private async callOpenRouter(
    messages: OpenRouterMessage[],
    options?: { temperature?: number; max_tokens?: number; model?: string }
  ): Promise<string> {
    if (!this.openRouterApiKey) {
      throw new Error("OpenRouter API key is not configured. Please add your OpenRouter API key in Models settings or .env.")
    }

    const targetModel = options?.model || this.openRouterModel

    try {
      const body: Record<string, any> = {
        model: targetModel,
        messages,
        temperature: options?.temperature ?? 0.7
      }
      if (options?.max_tokens) {
        body.max_tokens = options.max_tokens
      }

      const response = await fetch(this.openRouterUrl, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${this.openRouterApiKey}`,
          "HTTP-Referer": "https://github.com/Prat011/free-cluely",
          "X-Title": "Free Cluely"
        },
        body: JSON.stringify(body)
      })

      const data: OpenRouterResponse = await response.json().catch(() => ({}))

      if (!response.ok) {
        const apiError = data?.error?.message || `${response.status} ${response.statusText}`
        throw new Error(`OpenRouter API error (${targetModel}): ${apiError}`)
      }

      const content = data.choices?.[0]?.message?.content
      if (typeof content === "string") {
        return content
      }
      if (Array.isArray(content)) {
        return content
          .map((part) => (typeof part?.text === "string" ? part.text : ""))
          .join("")
          .trim()
      }

      throw new Error(`OpenRouter returned an empty response for model ${targetModel}`)
    } catch (error: any) {
      console.error("[LLMHelper] Error calling OpenRouter:", error)
      throw error instanceof Error ? error : new Error(String(error))
    }
  }

  private async analyzeAudioWithOpenRouter(
    base64Audio: string,
    format: string,
    prompt: string
  ): Promise<string> {
    const isKnownNonAudioModel = /^(deepseek\/|qwen\/qwen4-)/i.test(this.openRouterModel)

    if (!isKnownNonAudioModel) {
      try {
        return await this.callOpenRouter([
          {
            role: "user",
            content: [
              { type: "text", text: prompt },
              { type: "input_audio", input_audio: { data: base64Audio, format } }
            ]
          }
        ])
      } catch (error: any) {
        const msg = String(error?.message || "")
        if (!/audio/i.test(msg)) {
          throw error
        }
        console.log(
          `[LLMHelper] Model ${this.openRouterModel} does not support direct audio input; transcribing via ${this.openRouterAudioModel}`
        )
      }
    } else {
      console.log(
        `[LLMHelper] Transcribing audio via ${this.openRouterAudioModel} for ${this.openRouterModel}`
      )
    }

    const transcript = await this.callOpenRouter(
      [
        {
          role: "user",
          content: [
            {
              type: "text",
              text: "Transcribe this audio clip accurately. Return only the transcription (or a brief description of non-speech sounds if there is no speech)."
            },
            { type: "input_audio", input_audio: { data: base64Audio, format } }
          ]
        }
      ],
      { model: this.openRouterAudioModel, temperature: 0 }
    )

    return this.callOpenRouter([
      {
        role: "user",
        content: `${prompt}\n\nAudio transcript:\n"""\n${transcript}\n"""`
      }
    ])
  }

  private async callOllama(prompt: string): Promise<string> {
    try {
      const response = await fetch(`${this.ollamaUrl}/api/generate`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: this.ollamaModel,
          prompt: prompt,
          stream: false,
          options: {
            temperature: 0.7,
            top_p: 0.9,
          }
        }),
      })

      if (!response.ok) {
        throw new Error(`Ollama API error: ${response.status} ${response.statusText}`)
      }

      const data: OllamaResponse = await response.json()
      return data.response
    } catch (error) {
      console.error("[LLMHelper] Error calling Ollama:", error)
      throw new Error(`Failed to connect to Ollama: ${error.message}. Make sure Ollama is running on ${this.ollamaUrl}`)
    }
  }

  private async checkOllamaAvailable(): Promise<boolean> {
    try {
      const response = await fetch(`${this.ollamaUrl}/api/tags`)
      return response.ok
    } catch {
      return false
    }
  }

  private async initializeOllamaModel(): Promise<void> {
    try {
      const availableModels = await this.getOllamaModels()
      if (availableModels.length === 0) {
        console.warn("[LLMHelper] No Ollama models found")
        return
      }

      // Check if current model exists, if not use the first available
      if (!availableModels.includes(this.ollamaModel)) {
        this.ollamaModel = availableModels[0]
        console.log(`[LLMHelper] Auto-selected first available model: ${this.ollamaModel}`)
      }

      // Test the selected model works
      const testResult = await this.callOllama("Hello")
      console.log(`[LLMHelper] Successfully initialized with model: ${this.ollamaModel}`)
    } catch (error) {
      console.error(`[LLMHelper] Failed to initialize Ollama model: ${error.message}`)
      // Try to use first available model as fallback
      try {
        const models = await this.getOllamaModels()
        if (models.length > 0) {
          this.ollamaModel = models[0]
          console.log(`[LLMHelper] Fallback to: ${this.ollamaModel}`)
        }
      } catch (fallbackError) {
        console.error(`[LLMHelper] Fallback also failed: ${fallbackError.message}`)
      }
    }
  }

  public async extractProblemFromImages(imagePaths: string[]) {
    try {
      const prompt = `${this.systemPrompt}\n\nYou are a wingman. Please analyze these images and extract the following information in JSON format:\n{
  "problem_statement": "A clear statement of the problem or situation depicted in the images.",
  "context": "Relevant background or context from the images.",
  "suggested_responses": ["First possible answer or action", "Second possible answer or action", "..."],
  "reasoning": "Explanation of why these suggestions are appropriate."
}\nImportant: Return ONLY the JSON object, without any markdown formatting or code blocks.`

      if (this.provider === "openrouter") {
        const dataUrls = await Promise.all(imagePaths.map(p => this.fileToImageDataUrl(p)))
        const content: OpenRouterContentPart[] = [
          { type: "text", text: prompt },
          ...dataUrls.map(url => ({ type: "image_url" as const, image_url: { url } }))
        ]
        const raw = await this.callOpenRouter([{ role: "user", content }])
        return JSON.parse(this.cleanJsonResponse(raw))
      }

      if (!this.model) {
        throw new Error(`Image problem extraction requires Gemini or OpenRouter (current provider: ${this.provider})`)
      }

      const imageParts = await Promise.all(imagePaths.map(p => this.fileToGenerativePart(p)))
      const result = await this.model.generateContent([prompt, ...imageParts])
      const response = await result.response
      const text = this.cleanJsonResponse(response.text())
      return JSON.parse(text)
    } catch (error) {
      console.error("Error extracting problem from images:", error)
      throw error
    }
  }

  public async generateSolution(problemInfo: any) {
    const prompt = `${this.systemPrompt}\n\nGiven this problem or situation:\n${JSON.stringify(problemInfo, null, 2)}\n\nPlease provide your response in the following JSON format:\n{
  "solution": {
    "code": "The code or main answer here.",
    "problem_statement": "Restate the problem or situation.",
    "context": "Relevant background/context.",
    "suggested_responses": ["First possible answer or action", "Second possible answer or action", "..."],
    "reasoning": "Explanation of why these suggestions are appropriate."
  }
}\nImportant: Return ONLY the JSON object, without any markdown formatting or code blocks.`

    console.log(`[LLMHelper] Calling ${this.provider} LLM for solution...`);
    try {
      let rawText: string
      if (this.provider === "openrouter") {
        rawText = await this.callOpenRouter([{ role: "user", content: prompt }])
      } else if (this.provider === "ollama") {
        rawText = await this.callOllama(prompt)
      } else {
        if (!this.model) {
          throw new Error("No Gemini model configured")
        }
        const result = await this.model.generateContent(prompt)
        const response = await result.response
        rawText = response.text()
      }
      console.log(`[LLMHelper] ${this.provider} LLM returned result.`);
      const text = this.cleanJsonResponse(rawText)
      const parsed = JSON.parse(text)
      console.log("[LLMHelper] Parsed LLM response:", parsed)
      return parsed
    } catch (error) {
      console.error("[LLMHelper] Error in generateSolution:", error);
      throw error;
    }
  }

  public async debugSolutionWithImages(problemInfo: any, currentCode: string, debugImagePaths: string[]) {
    try {
      const prompt = `${this.systemPrompt}\n\nYou are a wingman. Given:\n1. The original problem or situation: ${JSON.stringify(problemInfo, null, 2)}\n2. The current response or approach: ${currentCode}\n3. The debug information in the provided images\n\nPlease analyze the debug information and provide feedback in this JSON format:\n{
  "solution": {
    "code": "The code or main answer here.",
    "problem_statement": "Restate the problem or situation.",
    "context": "Relevant background/context.",
    "suggested_responses": ["First possible answer or action", "Second possible answer or action", "..."],
    "reasoning": "Explanation of why these suggestions are appropriate."
  }
}\nImportant: Return ONLY the JSON object, without any markdown formatting or code blocks.`

      if (this.provider === "openrouter") {
        const dataUrls = await Promise.all(debugImagePaths.map(p => this.fileToImageDataUrl(p)))
        const content: OpenRouterContentPart[] = [
          { type: "text", text: prompt },
          ...dataUrls.map(url => ({ type: "image_url" as const, image_url: { url } }))
        ]
        const raw = await this.callOpenRouter([{ role: "user", content }])
        const parsed = JSON.parse(this.cleanJsonResponse(raw))
        console.log("[LLMHelper] Parsed debug LLM response:", parsed)
        return parsed
      }

      if (!this.model) {
        throw new Error(`Image debugging requires Gemini or OpenRouter (current provider: ${this.provider})`)
      }

      const imageParts = await Promise.all(debugImagePaths.map(p => this.fileToGenerativePart(p)))
      const result = await this.model.generateContent([prompt, ...imageParts])
      const response = await result.response
      const text = this.cleanJsonResponse(response.text())
      const parsed = JSON.parse(text)
      console.log("[LLMHelper] Parsed debug LLM response:", parsed)
      return parsed
    } catch (error) {
      console.error("Error debugging solution with images:", error)
      throw error
    }
  }

  public async analyzeAudioFile(audioPath: string) {
    try {
      const audioData = await fs.promises.readFile(audioPath);
      const base64Audio = audioData.toString("base64");
      const prompt = `${this.systemPrompt}\n\nGive ONLY the direct, concise answer or solution to what is asked in this audio clip. Do not describe the audio or add filler next steps. Do not return JSON.`;

      if (this.provider === "openrouter") {
        const format = this.getAudioFormat(undefined, audioPath);
        const text = await this.analyzeAudioWithOpenRouter(base64Audio, format, prompt);
        return { text, timestamp: Date.now() };
      }

      if (!this.model) {
        throw new Error(`Audio analysis requires Gemini or an audio-capable OpenRouter model (current provider: ${this.provider})`);
      }

      const audioPart = {
        inlineData: {
          data: base64Audio,
          mimeType: "audio/mp3"
        }
      };
      const result = await this.model.generateContent([prompt, audioPart]);
      const response = await result.response;
      const text = response.text();
      return { text, timestamp: Date.now() };
    } catch (error) {
      console.error("Error analyzing audio file:", error);
      throw error;
    }
  }

  public async analyzeAudioFromBase64(data: string, mimeType: string) {
    try {
      const prompt = `${this.systemPrompt}\n\nGive ONLY the direct, concise answer or solution to what is asked in this audio clip. Do not describe the audio or add filler next steps. Do not return JSON.`;

      if (this.provider === "openrouter") {
        const format = this.getAudioFormat(mimeType);
        const text = await this.analyzeAudioWithOpenRouter(data, format, prompt);
        return { text, timestamp: Date.now() };
      }

      if (!this.model) {
        throw new Error(`Audio analysis requires Gemini or an audio-capable OpenRouter model (current provider: ${this.provider})`);
      }

      const audioPart = {
        inlineData: {
          data,
          mimeType
        }
      };
      const result = await this.model.generateContent([prompt, audioPart]);
      const response = await result.response;
      const text = response.text();
      return { text, timestamp: Date.now() };
    } catch (error) {
      console.error("Error analyzing audio from base64:", error);
      throw error;
    }
  }

  public async analyzeImageFile(imagePath: string) {
    try {
      const prompt = `${this.systemPrompt}\n\nLook at this screenshot and give ONLY the direct solution or answer to the problem or question shown. If the solution involves code, include a brief explanation right after the code block of what the code does. Ignore unrelated UI/browser elements, do not describe the screenshot, and do not suggest extra next steps. Do not return JSON.`;

      if (this.provider === "openrouter") {
        const dataUrl = await this.fileToImageDataUrl(imagePath);
        const text = await this.callOpenRouter([
          {
            role: "user",
            content: [
              { type: "text", text: prompt },
              { type: "image_url", image_url: { url: dataUrl } }
            ]
          }
        ]);
        return { text, timestamp: Date.now() };
      }

      if (!this.model) {
        throw new Error(`Image analysis requires Gemini or OpenRouter (current provider: ${this.provider})`);
      }

      const imagePart = await this.fileToGenerativePart(imagePath);
      const result = await this.model.generateContent([prompt, imagePart]);
      const response = await result.response;
      const text = response.text();
      return { text, timestamp: Date.now() };
    } catch (error) {
      console.error("Error analyzing image file:", error);
      throw error;
    }
  }

  public async chatWithGemini(message: string): Promise<string> {
    try {
      if (this.provider === "openrouter") {
        return this.callOpenRouter([
          { role: "system", content: this.systemPrompt },
          { role: "user", content: message }
        ]);
      } else if (this.provider === "ollama") {
        return this.callOllama(message);
      } else if (this.model) {
        const result = await this.model.generateContent(message);
        const response = await result.response;
        return response.text();
      } else {
        throw new Error("No LLM provider configured");
      }
    } catch (error) {
      console.error("[LLMHelper] Error in chatWithGemini:", error);
      throw error;
    }
  }

  public async chat(message: string): Promise<string> {
    return this.chatWithGemini(message);
  }

  public isUsingOllama(): boolean {
    return this.provider === "ollama";
  }

  public isUsingOpenRouter(): boolean {
    return this.provider === "openrouter";
  }

  public hasOpenRouterApiKey(): boolean {
    return Boolean(this.openRouterApiKey || process.env.OPENROUTER_API_KEY);
  }

  public getOpenRouterModels(): OpenRouterModelOption[] {
    return OPENROUTER_MODELS;
  }

  public async getOllamaModels(): Promise<string[]> {
    try {
      const response = await fetch(`${this.ollamaUrl}/api/tags`);
      if (!response.ok) throw new Error('Failed to fetch models');
      
      const data = await response.json();
      return data.models?.map((model: any) => model.name) || [];
    } catch (error) {
      console.error("[LLMHelper] Error fetching Ollama models:", error);
      return [];
    }
  }

  public getCurrentProvider(): LLMProvider {
    return this.provider;
  }

  public getCurrentModel(): string {
    if (this.provider === "ollama") return this.ollamaModel;
    if (this.provider === "openrouter") return this.openRouterModel;
    return "gemini-2.0-flash";
  }

  public async switchToOllama(model?: string, url?: string): Promise<void> {
    this.provider = "ollama";
    this.useOllama = true;
    if (url) this.ollamaUrl = url;
    
    if (model) {
      this.ollamaModel = model;
    } else {
      // Auto-detect first available model
      await this.initializeOllamaModel();
    }
    
    console.log(`[LLMHelper] Switched to Ollama: ${this.ollamaModel} at ${this.ollamaUrl}`);
  }

  public async switchToGemini(apiKey?: string): Promise<void> {
    const resolvedKey = apiKey?.trim() || process.env.GEMINI_API_KEY;
    if (apiKey?.trim()) {
      const genAI = new GoogleGenerativeAI(apiKey.trim());
      this.model = genAI.getGenerativeModel({ model: "gemini-2.0-flash" });
    } else if (!this.model && resolvedKey) {
      const genAI = new GoogleGenerativeAI(resolvedKey);
      this.model = genAI.getGenerativeModel({ model: "gemini-2.0-flash" });
    }
    
    if (!this.model) {
      throw new Error("No Gemini API key provided and no existing model instance");
    }
    
    this.provider = "gemini";
    this.useOllama = false;
    console.log("[LLMHelper] Switched to Gemini");
  }

  public async switchToOpenRouter(apiKey?: string, model?: string): Promise<void> {
    const trimmedKey = apiKey?.trim();
    if (trimmedKey) {
      this.openRouterApiKey = trimmedKey;
    } else if (!this.openRouterApiKey && process.env.OPENROUTER_API_KEY) {
      this.openRouterApiKey = process.env.OPENROUTER_API_KEY;
    }

    if (!this.openRouterApiKey) {
      throw new Error("No OpenRouter API key provided. Enter your key or set OPENROUTER_API_KEY in .env");
    }

    const trimmedModel = model?.trim();
    if (trimmedModel) {
      this.openRouterModel = trimmedModel;
    }

    this.provider = "openrouter";
    this.useOllama = false;
    console.log(`[LLMHelper] Switched to OpenRouter: ${this.openRouterModel}`);
  }

  public async testConnection(): Promise<{ success: boolean; error?: string }> {
    try {
      if (this.provider === "openrouter") {
        if (!this.openRouterApiKey) {
          return { success: false, error: "No OpenRouter API key configured" };
        }
        const text = await this.callOpenRouter(
          [{ role: "user", content: "Reply with OK." }],
          { max_tokens: 16, temperature: 0 }
        );
        if (text) {
          return { success: true };
        }
        return { success: false, error: "Empty response from OpenRouter" };
      } else if (this.provider === "ollama") {
        const available = await this.checkOllamaAvailable();
        if (!available) {
          return { success: false, error: `Ollama not available at ${this.ollamaUrl}` };
        }
        // Test with a simple prompt
        await this.callOllama("Hello");
        return { success: true };
      } else {
        if (!this.model) {
          return { success: false, error: "No Gemini model configured" };
        }
        // Test with a simple prompt
        const result = await this.model.generateContent("Hello");
        const response = await result.response;
        const text = response.text(); // Ensure the response is valid
        if (text) {
          return { success: true };
        } else {
          return { success: false, error: "Empty response from Gemini" };
        }
      }
    } catch (error: any) {
      return { success: false, error: error.message };
    }
  }
} 