require("dotenv").config();

const express = require("express");
const multer = require("multer");
const path = require("path");
const { GoogleGenAI, Type } = require("@google/genai");

const app = express();
const PORT = process.env.PORT || 3000;

if (!process.env.GEMINI_API_KEY) {
    console.warn("Warning: GEMINI_API_KEY is not set in .env");
}

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const ALLOWED_EXTENSIONS = new Set([".mp3", ".wav", ".mp4", ".webm", ".mov"]);
const EXT_TO_MIME = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime"
};

// Store uploaded media in memory (up to 20 MB) for direct Gemini inline processing.
const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: 20 * 1024 * 1024 },
    fileFilter: (_req, file, cb) => {
        const ext = path.extname(file.originalname).toLowerCase();
        if (
            ALLOWED_EXTENSIONS.has(ext) ||
            file.mimetype.startsWith("audio/") ||
            file.mimetype.startsWith("video/")
        ) {
            cb(null, true);
        } else {
            cb(new Error("Only .mp3, .wav, .mp4, .webm, or .mov files are supported."));
        }
    }
});

app.use(express.json({ limit: "2mb" }));
app.use(express.static(__dirname));

const transcriptionSchema = {
    type: Type.OBJECT,
    properties: {
        transcript: {
            type: Type.STRING,
            description: "Full verbatim transcript of the audio recording, including filler words if spoken."
        },
        sentences: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
            description: "Transcript split into individual sentences."
        },
        estimated_wpm: {
            type: Type.INTEGER,
            description: "Estimated speaking pace in words per minute based on the audio duration."
        }
    },
    required: ["transcript", "sentences", "estimated_wpm"]
};

const TRANSCRIPTION_PROMPT = `Listen carefully to the attached audio recording and transcribe it verbatim (preserving spoken filler words like "um", "uh", "like", "you know").
Split the transcript into individual sentences, and estimate the speaking pace in words per minute (estimated_wpm) based on the audio duration.`;

const analysisSchema = {
    type: Type.OBJECT,
    properties: {
        transcript: {
            type: Type.STRING,
            description: "Full verbatim transcript of the audio recording."
        },
        sentences: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
            description: "Transcript split into individual sentences."
        },
        grammar_issues: {
            type: Type.ARRAY,
            description: "Grammar, phrasing, or clarity issues found in the transcript.",
            items: {
                type: Type.OBJECT,
                properties: {
                    rule_id: { type: Type.STRING },
                    message: { type: Type.STRING },
                    context: { type: Type.STRING },
                    suggestion: { type: Type.STRING }
                },
                required: ["rule_id", "message", "context", "suggestion"]
            }
        },
        empathy: {
            type: Type.OBJECT,
            properties: {
                count: { type: Type.INTEGER },
                phrases_found: { type: Type.ARRAY, items: { type: Type.STRING } },
                score: {
                    type: Type.NUMBER,
                    description: "Empathy score between 0 and 1 (empathy count divided by total sentences)."
                }
            },
            required: ["count", "phrases_found", "score"]
        },
        hedging_confidence: {
            type: Type.OBJECT,
            properties: {
                hedge_count: { type: Type.INTEGER },
                phrases_found: { type: Type.ARRAY, items: { type: Type.STRING } },
                confidence_score: {
                    type: Type.NUMBER,
                    description: "Confidence score between 0 and 1: 1 - (hedge_count / total_sentences)."
                }
            },
            required: ["hedge_count", "phrases_found", "confidence_score"]
        },
        delivery_metrics: {
            type: Type.OBJECT,
            properties: {
                total_filler_word_counts: { type: Type.INTEGER },
                filler_words_found: { type: Type.ARRAY, items: { type: Type.STRING } },
                profane_word_counts: { type: Type.INTEGER },
                estimated_wpm: { type: Type.INTEGER }
            },
            required: [
                "total_filler_word_counts",
                "filler_words_found",
                "profane_word_counts",
                "estimated_wpm"
            ]
        },
        pyramid_feedback: {
            type: Type.OBJECT,
            properties: {
                main_message: {
                    type: Type.OBJECT,
                    properties: {
                        score: { type: Type.INTEGER, description: "Score out of 10" },
                        feedback: { type: Type.STRING }
                    },
                    required: ["score", "feedback"]
                },
                structure: {
                    type: Type.OBJECT,
                    properties: {
                        score: { type: Type.INTEGER, description: "Score out of 10" },
                        feedback: { type: Type.STRING }
                    },
                    required: ["score", "feedback"]
                },
                arguments: {
                    type: Type.OBJECT,
                    properties: {
                        score: { type: Type.INTEGER, description: "Score out of 10" },
                        feedback: { type: Type.STRING }
                    },
                    required: ["score", "feedback"]
                },
                evidence: {
                    type: Type.OBJECT,
                    properties: {
                        score: { type: Type.INTEGER, description: "Score out of 10" },
                        feedback: { type: Type.STRING }
                    },
                    required: ["score", "feedback"]
                },
                overall_evaluation: { type: Type.STRING },
                total_score: { type: Type.STRING, description: "Sum out of 40, e.g. '33/40'" },
                improvement_suggestions: {
                    type: Type.ARRAY,
                    items: { type: Type.STRING }
                },
                closing_remark: { type: Type.STRING }
            },
            required: [
                "main_message",
                "structure",
                "arguments",
                "evidence",
                "overall_evaluation",
                "total_score",
                "improvement_suggestions",
                "closing_remark"
            ]
        }
    },
    required: [
        "transcript",
        "sentences",
        "grammar_issues",
        "empathy",
        "hedging_confidence",
        "delivery_metrics",
        "pyramid_feedback"
    ]
};

const ANALYSIS_PROMPT = `You are an expert speech transcriber and communication coach.
Listen carefully to the attached audio recording and perform the following:
1. Transcribe the audio verbatim and split it into sentences.
2. Identify any grammar or phrasing issues (with rule_id, message, context, and suggestion).
3. Detect empathy/politeness phrases (e.g., "I understand", "sorry to hear", "let me help", "thank you") and compute empathy.score = clamp(count / max(sentences.length, 1), 0, 1).
4. Detect hedging/uncertainty phrases (e.g., "maybe", "I think", "sort of", "kind of", "perhaps", "probably") and compute confidence_score = clamp(1 - (hedge_count / max(sentences.length, 1)), 0, 1).
5. Count filler words (e.g., "um", "uh", "like", "you know"), profane words, and estimate speaking pace in words per minute (estimated_wpm).
6. Evaluate the communication using the Pyramid Principle across four dimensions (each scored 0-10):
   - main_message: Is the core takeaway or recommendation stated clearly up front?
   - structure: Are supporting points logically grouped with clear transitions?
   - arguments: Are the claims coherent and persuasive?
   - evidence: Are claims backed by concrete examples, data, or reasoning?
   Compute total_score as "<sum>/40", give an overall_evaluation label (e.g., "Excellent", "Good", "Fair", "Needs Improvement"), actionable improvement_suggestions, and a closing_remark.`;

app.get("/api/health", (_req, res) => {
    res.json({
        status: "ok",
        hasApiKey: Boolean(process.env.GEMINI_API_KEY)
    });
});

const MODEL_FALLBACKS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite"
];

async function generateWithFallback(params) {
    let lastError;
    for (const model of MODEL_FALLBACKS) {
        for (let attempt = 1; attempt <= 2; attempt++) {
            try {
                return await ai.models.generateContent({ ...params, model });
            } catch (err) {
                lastError = err;
                const status = err?.status || err?.code;
                const msg = String(err?.message || "");
                const isFallbackable =
                    status === 503 ||
                    status === 429 ||
                    status === 404 ||
                    msg.includes("UNAVAILABLE") ||
                    msg.includes("high demand") ||
                    msg.includes("NOT_FOUND");

                if (!isFallbackable) {
                    throw err;
                }
                if (attempt === 1) {
                    await new Promise((r) => setTimeout(r, 800));
                }
            }
        }
    }
    throw lastError;
}

const EMPATHY_PHRASES = [
    "i understand",
    "sorry to hear",
    "let me help",
    "i hear you",
    "that makes sense",
    "thank you",
    "thanks for",
    "i appreciate",
    "happy to help",
    "completely understand",
    "totally understand",
    "please let me know",
    "sorry about that",
    "i apologize"
];

const HEDGE_PHRASES = [
    "maybe",
    "i think",
    "sort of",
    "kind of",
    "perhaps",
    "probably",
    "i guess",
    "a bit",
    "a little",
    "might be",
    "could be",
    "in my opinion",
    "supposedly",
    "or something"
];

function escapeRegex(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function findPhraseMatches(text, phrases) {
    if (!text) return { count: 0, phrasesFound: [] };
    const pattern = new RegExp(
        `\\b(?:${phrases.map(escapeRegex).join("|")})\\b`,
        "gi"
    );
    const matches = [...text.matchAll(pattern)].map((m) => m[0]);
    return {
        count: matches.length,
        phrasesFound: matches
    };
}

function applyDeterministicMetrics(parsed) {
    const transcript = parsed.transcript || "";
    const sentences = Array.isArray(parsed.sentences) && parsed.sentences.length > 0
        ? parsed.sentences
        : transcript.split(/[.!?]+/).map((s) => s.trim()).filter(Boolean);
    const totalSentences = Math.max(sentences.length, 1);

    const empathyHits = findPhraseMatches(transcript, EMPATHY_PHRASES);
    const hedgeHits = findPhraseMatches(transcript, HEDGE_PHRASES);
    const fillerCount = Number(parsed.delivery_metrics?.total_filler_word_counts) || 0;
    const totalWords = Math.max(transcript.trim().split(/\s+/).filter(Boolean).length, 1);
    const fillerRatio = (fillerCount + 2 * hedgeHits.count) / totalWords;

    parsed.sentences = sentences;
    parsed.empathy = {
        count: empathyHits.count,
        phrases_found: empathyHits.phrasesFound,
        score: Number(Math.min(1, empathyHits.count / totalSentences).toFixed(2))
    };
    parsed.hedging_confidence = {
        hedge_count: hedgeHits.count,
        phrases_found: hedgeHits.phrasesFound,
        confidence_score: Number(Math.exp(-2.5 * fillerRatio).toFixed(2))
    };
    return parsed;
}

function handleGeminiError(res, err, fallbackMessage) {
    console.error("Gemini error:", err);
    const msg = String(err?.message || "");
    if (err?.status === 503 || msg.includes("UNAVAILABLE") || msg.includes("high demand")) {
        return res.status(503).json({
            error: "Gemini is temporarily busy (high demand). Please wait a few seconds and try again."
        });
    }
    return res.status(500).json({
        error: err.message || fallbackMessage
    });
}

function extractYouTubeId(rawUrl) {
    try {
        const parsed = new URL(String(rawUrl || "").trim());
        const host = parsed.hostname.replace(/^www\./, "");
        if (host === "youtu.be") {
            return parsed.pathname.slice(1).split("/")[0] || null;
        }
        if (host === "youtube.com" || host === "m.youtube.com") {
            if (parsed.pathname === "/watch") {
                return parsed.searchParams.get("v");
            }
            const match = parsed.pathname.match(/^\/(?:shorts|embed|live)\/([^/?]+)/);
            if (match) return match[1];
        }
        return null;
    } catch {
        return null;
    }
}

async function transcribeMediaPart(mediaPart) {
    const response = await generateWithFallback({
        contents: [
            {
                role: "user",
                parts: [{ text: TRANSCRIPTION_PROMPT }, mediaPart]
            }
        ],
        config: {
            responseMimeType: "application/json",
            responseSchema: transcriptionSchema
        }
    });

    const parsed = JSON.parse(response.text);
    return {
        transcript: parsed.transcript || "",
        sentences: Array.isArray(parsed.sentences) ? parsed.sentences : [],
        estimated_wpm: parsed.estimated_wpm || 0
    };
}

app.post("/api/transcribe", upload.single("audio"), async (req, res) => {
    try {
        if (!req.file) {
            return res.status(400).json({ error: "Please upload an audio or video file." });
        }

        if (!process.env.GEMINI_API_KEY) {
            return res.status(500).json({ error: "Server is missing GEMINI_API_KEY." });
        }

        const ext = path.extname(req.file.originalname).toLowerCase();
        const mimeType = req.file.mimetype && req.file.mimetype !== "application/octet-stream"
            ? req.file.mimetype
            : EXT_TO_MIME[ext] || "audio/mpeg";

        const result = await transcribeMediaPart({
            inlineData: {
                mimeType,
                data: req.file.buffer.toString("base64")
            }
        });

        res.json({
            fileName: req.file.originalname,
            fileSizeBytes: req.file.size,
            ...result
        });
    } catch (err) {
        handleGeminiError(res, err, "Failed to transcribe media with Gemini.");
    }
});

app.post("/api/transcribe-youtube", async (req, res) => {
    try {
        const videoId = extractYouTubeId(req.body?.url);
        if (!videoId) {
            return res.status(400).json({ error: "Please enter a valid public YouTube URL." });
        }

        if (!process.env.GEMINI_API_KEY) {
            return res.status(500).json({ error: "Server is missing GEMINI_API_KEY." });
        }

        const canonicalUrl = `https://www.youtube.com/watch?v=${videoId}`;
        const result = await transcribeMediaPart({
            fileData: { fileUri: canonicalUrl }
        });

        res.json({
            fileName: `YouTube (${videoId})`,
            youtubeId: videoId,
            youtubeUrl: canonicalUrl,
            ...result
        });
    } catch (err) {
        handleGeminiError(res, err, "Failed to transcribe YouTube video. Make sure it is public.");
    }
});

app.post("/api/analyze", async (req, res) => {
    try {
        const { transcript, sentences, estimated_wpm } = req.body || {};
        if (!transcript || !String(transcript).trim()) {
            return res.status(400).json({ error: "Transcript text is required for analysis." });
        }

        if (!process.env.GEMINI_API_KEY) {
            return res.status(500).json({ error: "Server is missing GEMINI_API_KEY." });
        }

        const textPrompt = `${ANALYSIS_PROMPT}\n\nTranscript to analyze:\n"""\n${transcript}\n"""`;

        const response = await generateWithFallback({
            contents: [
                {
                    role: "user",
                    parts: [{ text: textPrompt }]
                }
            ],
            config: {
                responseMimeType: "application/json",
                responseSchema: analysisSchema
            }
        });

        const parsed = JSON.parse(response.text);
        parsed.transcript = transcript;
        if (Array.isArray(sentences) && sentences.length > 0) {
            parsed.sentences = sentences;
        }
        if (typeof estimated_wpm === "number" && estimated_wpm > 0) {
            parsed.delivery_metrics = parsed.delivery_metrics || {};
            parsed.delivery_metrics.estimated_wpm = estimated_wpm;
        }

        applyDeterministicMetrics(parsed);
        res.json({ analysis: parsed });
    } catch (err) {
        handleGeminiError(res, err, "Failed to analyze transcript with Gemini.");
    }
});

app.use((err, _req, res, _next) => {
    if (err) {
        return res.status(400).json({ error: err.message });
    }
    res.status(500).json({ error: "Unexpected server error." });
});

if (require.main === module) {
    app.listen(PORT, () => {
        console.log(`AudioText server running at http://localhost:${PORT}`);
    });
}

module.exports = app;

