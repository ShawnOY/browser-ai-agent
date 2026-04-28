import {
    AutoProcessor,
    AutoModelForImageTextToText,
    TextStreamer,
    RawImage
} from '@huggingface/transformers';

/**
 * The Web Worker script that manages the initialization and execution of the Hugging Face Transformers.js AI model.
 * It loads the onnx-community/gemma-4-E4B-it-ONNX model and processes incoming generation requests.
 * @module AIWorker
 */

/**
 * The processor instance for handling text and image tokenization.
 * @type {any}
 */
let processor;

/**
 * The loaded AI model instance.
 * @type {any}
 */
let model;

/**
 * Array storing the conversational history for context-aware generation.
 * @type {Array<Object>}
 */
let chatHistory = [];

/**
 * The Hugging Face model ID used for generation.
 * @constant {string}
 */
const MODEL_ID = "onnx-community/gemma-4-E4B-it-ONNX";

/**
 * Global message handler for the Web Worker.
 * Receives messages from the main thread and routes them to appropriate handler functions.
 *
 * @listens message
 * @param {MessageEvent} e - The message event.
 * @param {Object} e.data - The data payload sent from the main thread.
 * @param {string} e.data.type - The type of action to perform ('load', 'generate', 'clear').
 * @param {Object} [e.data.data] - Additional data needed for the action.
 */
self.onmessage = async (e) => {
    const { type, data } = e.data;

    switch (type) {
        case 'load':
            await loadModel(data.isWebGPUAvailable);
            break;
        case 'generate':
            await handleGenerate(data);
            break;
        case 'clear':
            chatHistory = [];
            break;
    }
};

/**
 * Initializes and loads the AI model and processor from the Hugging Face hub.
 * Configures the model to use WebGPU (if available) with appropriate data types.
 *
 * @async
 * @function loadModel
 * @param {boolean} isWebGPUAvailable - Indicates whether WebGPU is supported by the client.
 */
async function loadModel(isWebGPUAvailable) {
    try {
        self.postMessage({ type: 'status', data: 'Initializing Agent...' });

        processor = await AutoProcessor.from_pretrained(MODEL_ID, {
            progress_callback: (data) => self.postMessage({ type: 'progress', data })
        });

        model = await AutoModelForImageTextToText.from_pretrained(MODEL_ID, {
            dtype: isWebGPUAvailable ? 'q4f16' : 'q8',
            device: isWebGPUAvailable ? 'webgpu' : 'cpu',
            progress_callback: (data) => self.postMessage({ type: 'progress', data })
        });

        self.postMessage({ type: 'status', data: 'Finalizing & Compiling Agent...' });
        self.postMessage({ type: 'ready' });
    } catch (error) {
        console.error('Worker init error:', error);
        self.postMessage({ type: 'error', data: error.message });
    }
}

/**
 * Handles generating a response based on user input text and an optional image.
 *
 * @async
 * @function handleGenerate
 * @param {Object} request - The generation request payload.
 * @param {string} request.text - The textual prompt entered by the user.
 * @param {string|null} request.imageSrc - Optional base64 Data URL of an uploaded image.
 */
async function handleGenerate({ text, imageSrc }) {
    try {
        // Prepare history
        const userMessage = {
            role: 'user',
            content: imageSrc
                ? [{ type: 'image' }, { type: 'text', text }]
                : [{ type: 'text', text }]
        };
        chatHistory.push(userMessage);

        let prompt = processor.apply_chat_template(chatHistory, {
            add_generation_prompt: true,
            tokenize: false,
            enable_thinking: true,
        });

        // Gemma-4 PLE requires a specific image token.
        // If the chat template didn't add it, we prepend it to the latest user message context.
        if (imageSrc && !prompt.includes('<|image|>') && !prompt.includes('<image>')) {
            prompt = prompt.replace('<|turn>user\n', '<|turn>user\n<|image|>\n');
        }

        console.log('Final Prompt:', prompt);

        let inputs;

        /**
         * Strips residual Gemma 4 turn-delimiter tokens from the answer text.
         * These leak through because skip_special_tokens is false (needed for
         * thinking-block detection). Known tokens: <turn|>, <|turn>.
         * @param {string} text
         * @returns {string}
         */
        function cleanAnswer(text) {
            return text
                .replace(/<turn\|>/g, '')
                .replace(/<\|turn>/g, '')
                .trimStart();
        }

        if (imageSrc) {
            const image = await RawImage.fromURL(imageSrc);
            inputs = await processor(prompt, image);
        } else {
            inputs = await processor(prompt);
        }

        // ── Gemma 4 thinking token delimiters ──────────────────────────────
        // Model output format when thinking is enabled:
        //   <|channel>thought\n[reasoning]<channel|>[final answer]
        const THINK_START = '<|channel>thought\n';
        const THINK_END = '<channel|>';

        let fullRawResponse = '';
        let thinkingText = '';
        let answerText = '';
        let inThinking = false;    // currently inside the <|channel>thought…<channel|> block
        let thinkingDone = false;  // the block has fully closed; answer streaming may begin

        const streamer = new TextStreamer(processor.tokenizer, {
            skip_prompt: true,
            skip_special_tokens: false,
            callback_function: (token) => {
                fullRawResponse += token;

                // ── Phase 1: buffering — do NOT emit stream until we know thinking is done ──
                if (!inThinking && !thinkingDone) {
                    if (fullRawResponse.includes(THINK_START)) {
                        // Thinking block has started
                        inThinking = true;
                        const startIdx = fullRawResponse.indexOf(THINK_START) + THINK_START.length;
                        const rest = fullRawResponse.slice(startIdx);
                        const endIdx = rest.indexOf(THINK_END);
                        if (endIdx !== -1) {
                            // Rare: both open and close arrived in the same flush
                            thinkingText = rest.slice(0, endIdx);
                            answerText = cleanAnswer(rest.slice(endIdx + THINK_END.length));
                            inThinking = false;
                            thinkingDone = true;
                            self.postMessage({ type: 'thinking', data: thinkingText });
                            if (answerText) self.postMessage({ type: 'stream', data: answerText });
                        } else {
                            thinkingText = rest;
                            self.postMessage({ type: 'thinking', data: thinkingText });
                        }
                    } else if (fullRawResponse.length > THINK_START.length + 5) {
                        // Safe window passed with no THINK_START — model skipped thinking.
                        // Flush everything accumulated so far as the answer.
                        thinkingDone = true;
                        answerText = cleanAnswer(fullRawResponse);
                        self.postMessage({ type: 'stream', data: answerText });
                    }
                    // else: still within safe window, keep buffering silently.
                    return;
                }

                // ── Phase 2: inside thinking block ────────────────────────────────────────
                if (inThinking) {
                    const startIdx = fullRawResponse.indexOf(THINK_START) + THINK_START.length;
                    const endIdx = fullRawResponse.indexOf(THINK_END);
                    if (endIdx !== -1) {
                        // Thinking block just closed
                        thinkingText = fullRawResponse.slice(startIdx, endIdx);
                        answerText = cleanAnswer(fullRawResponse.slice(endIdx + THINK_END.length));
                        inThinking = false;
                        thinkingDone = true;
                        self.postMessage({ type: 'thinking', data: thinkingText });
                        if (answerText) self.postMessage({ type: 'stream', data: answerText });
                    } else {
                        // Still reasoning — keep updating the thinking panel
                        thinkingText = fullRawResponse.slice(startIdx);
                        self.postMessage({ type: 'thinking', data: thinkingText });
                    }
                    return;
                }

                // ── Phase 3: thinkingDone — stream answer tokens normally ─────────────────
                const endIdx = fullRawResponse.indexOf(THINK_END);
                if (endIdx !== -1) {
                    answerText = cleanAnswer(fullRawResponse.slice(endIdx + THINK_END.length));
                } else {
                    answerText = cleanAnswer(fullRawResponse);
                }
                self.postMessage({ type: 'stream', data: answerText });
            }
        });

        await model.generate({
            ...inputs,
            max_new_tokens: 4096,
            streamer,
        });

        // For multi-turn history: only store the final answer (no thinking block),
        // as required by Gemma 4 multi-turn conversation guidelines.
        const historyText = answerText.trim() || fullRawResponse.trim();
        chatHistory.push({
            role: 'assistant',
            content: [{ type: 'text', text: historyText }]
        });

        self.postMessage({ type: 'complete' });

    } catch (error) {
        console.error('Worker generation error:', error);
        self.postMessage({ type: 'error', data: error.message });
    }
}
