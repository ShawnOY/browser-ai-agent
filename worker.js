import {
    AutoProcessor,
    AutoModelForImageTextToText,
    TextStreamer,
    RawImage
} from '@huggingface/transformers';

/**
 * Worker state
 */
let processor;
let model;
let chatHistory = [];
const MODEL_ID = "onnx-community/gemma-4-E4B-it-ONNX";

/**
 * Handle messages from main thread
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
 * Load model and processor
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
 * Handle generation request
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
        });

        // Gemma-4 PLE requires a specific image token. 
        // If the chat template didn't add it, we prepend it to the latest user message context.
        if (imageSrc && !prompt.includes('<|image|>') && !prompt.includes('<image>')) {
            // Default to <|image|> for Gemma-4
            prompt = prompt.replace('<|turn>user\n', '<|turn>user\n<|image|>\n');
        }

        console.log('Final Prompt:', prompt);

        let inputs;
        if (imageSrc) {
            const image = await RawImage.fromURL(imageSrc);
            // Use the multimodal-capable processor call
            inputs = await processor(prompt, image);
        } else {
            inputs = await processor(prompt);
        }

        let fullAiResponse = '';
        const streamer = new TextStreamer(processor.tokenizer, {
            skip_prompt: true,
            callback_function: (token) => {
                fullAiResponse += token;
                self.postMessage({ type: 'stream', data: fullAiResponse });
            }
        });

        await model.generate({
            ...inputs,
            max_new_tokens: 4096,
            streamer,
        });

        // Add to history
        chatHistory.push({
            role: 'assistant',
            content: [{ type: 'text', text: fullAiResponse }]
        });

        self.postMessage({ type: 'complete' });

    } catch (error) {
        console.error('Worker generation error:', error);
        self.postMessage({ type: 'error', data: error.message });
    }
}
