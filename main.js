import './style.css'
import { marked } from 'marked'

/**
 * Main application script for the Browser AI Agent.
 * Handles DOM interactions, file uploads, WebGPU capability checks, 
 * and communication with the Web Worker that runs the AI model.
 * @module MainAgent
 */

/**
 * Reference to the chat container element.
 * @type {HTMLElement}
 */
const chatContainer = document.getElementById('chat-container');

/**
 * Reference to the user input textarea.
 * @type {HTMLTextAreaElement}
 */
const userInput = document.getElementById('user-input');

/**
 * Reference to the send button.
 * @type {HTMLButtonElement}
 */
const sendBtn = document.getElementById('send-btn');

/**
 * Reference to the hidden image upload input.
 * @type {HTMLInputElement}
 */
const imageUpload = document.getElementById('image-upload');

/**
 * Reference to the image preview element.
 * @type {HTMLImageElement}
 */
const imagePreview = document.getElementById('image-preview');

/**
 * Reference to the preview container.
 * @type {HTMLElement}
 */
const previewContainer = document.getElementById('preview-container');

/**
 * Reference to the remove image button.
 * @type {HTMLButtonElement}
 */
const removeImageBtn = document.getElementById('remove-image');

/**
 * Reference to the status text indicator.
 * @type {HTMLElement}
 */
const statusText = document.getElementById('status-text');

/**
 * Reference to the status dot indicator.
 * @type {HTMLElement}
 */
const statusDot = document.getElementById('status-dot');

/**
 * Reference to the progress bar element.
 * @type {HTMLElement}
 */
const progressBar = document.getElementById('progress-bar');

/**
 * Reference to the progress label element.
 * @type {HTMLElement}
 */
const progressLabel = document.getElementById('progress-label');

/**
 * Reference to the progress container.
 * @type {HTMLElement}
 */
const progressContainer = document.getElementById('progress-container');

/**
 * The Web Worker instance handling the AI model processing.
 * @type {Worker}
 */
let worker;

/**
 * The currently uploaded and selected image in Data URL format.
 * @type {string|null}
 */
let currentImage = null;

/**
 * Reference to the DOM element representing the current AI response message.
 * @type {HTMLElement|null}
 */
let aiMsgContent = null;

/**
 * Reference to the DOM element representing the current AI thinking/reasoning block.
 * @type {HTMLElement|null}
 */
let aiThinkingContent = null;

/**
 * Flag indicating if WebGPU is available in the current environment.
 * @type {boolean}
 */
let isWebGPUAvailable = false;

/**
 * Map tracking the download progress of model files.
 * @type {Map<string, {loaded: number, total: number}>}
 */
const fileProgress = new Map();

/**
 * The last recorded overall progress percentage.
 * @type {number}
 */
let lastProgress = 0;

/**
 * Estimated total bytes for the AI model to calculate overall progress.
 * @constant {number}
 */
const ESTIMATED_TOTAL_BYTES = 2.5 * 1024 * 1024 * 1024;

/**
 * Checks if the browser supports WebGPU and can request an adapter.
 * 
 * @async
 * @function checkWebGPU
 * @returns {Promise<boolean>} True if WebGPU is supported and available, false otherwise.
 */
async function checkWebGPU() {
    if (!navigator.gpu) return false;
    try {
        const adapter = await navigator.gpu.requestAdapter();
        return !!adapter;
    } catch (e) {
        return false;
    }
}

/**
 * Updates the user interface with the current progress of model loading/downloading.
 * 
 * @function updateUIProgress
 * @param {Object} data - The progress data object.
 * @param {string} data.file - The filename being processed.
 * @param {string} data.status - The status of the file ('init', 'progress', 'done', 'cached', 'downloading').
 * @param {number} [data.loaded] - The number of bytes loaded so far.
 * @param {number} [data.total] - The total number of bytes for the file.
 * @param {number} [data.progress] - The progress percentage for the current file.
 */
function updateUIProgress(data) {
    if (!data.file) return;

    if (data.status === 'progress') {
        fileProgress.set(data.file, { loaded: data.loaded, total: data.total });
    } else if (data.status === 'done' || data.status === 'cached') {
        const current = fileProgress.get(data.file) || { loaded: 0, total: 0 };
        const total = data.total || current.total || 1024;
        fileProgress.set(data.file, { loaded: total, total: total });
    } else if (data.status === 'init') {
        statusText.textContent = `Initializing ${data.file.split('/').pop()}...`;
        return;
    }

    let totalLoaded = 0;
    let currentKnownTotal = 0;
    fileProgress.forEach(f => {
        totalLoaded += f.loaded;
        currentKnownTotal += f.total;
    });

    const effectiveTotal = Math.max(currentKnownTotal, ESTIMATED_TOTAL_BYTES);
    let currentProgress = (totalLoaded / effectiveTotal) * 100;
    
    currentProgress = Math.max(lastProgress, Math.min(currentProgress, 99.9));
    lastProgress = currentProgress;

    progressBar.style.width = `${currentProgress}%`;
    progressLabel.textContent = `${Math.round(currentProgress)}%`;
    
    const fileName = data.file.split('/').pop();
    
    if (data.status === 'init') {
        statusText.textContent = `Initializing ${fileName}...`;
    } else if (data.status === 'downloading') {
        statusText.textContent = `Starting download: ${fileName}`;
    } else if (data.status === 'progress') {
        statusText.textContent = `Downloading ${fileName}... (${data.progress.toFixed(1)}%)`;
    } else if (data.status === 'done') {
        statusText.textContent = `Compiling ${fileName}...`;
    } else if (data.status === 'cached') {
        statusText.textContent = `Loading ${fileName} from cache...`;
    }
}

/**
 * Initializes the application by checking WebGPU availability, 
 * starting the Web Worker, and setting up message handlers.
 * 
 * @async
 * @function init
 */
async function init() {
    isWebGPUAvailable = await checkWebGPU();
    
    if (!isWebGPUAvailable) {
        statusText.textContent = 'WebGPU not available (Using CPU)';
        statusDot.style.background = '#f59e0b';
    }

    // Create worker
    worker = new Worker(new URL('./worker.js', import.meta.url), {
        type: 'module'
    });

    // Handle worker messages
    worker.onmessage = (e) => {
        const { type, data } = e.data;

        switch (type) {
            case 'status':
                statusText.textContent = data;
                break;
            case 'progress':
                updateUIProgress(data);
                break;
            case 'ready':
                handleReady();
                break;
            case 'stream':
                if (aiMsgContent) {
                    aiMsgContent.innerHTML = marked.parse(data);
                    chatContainer.scrollTop = chatContainer.scrollHeight;
                }
                break;
            case 'thinking':
                if (aiThinkingContent) {
                    // Auto-open only on the very first token (content was empty)
                    const thinkingBlock = aiThinkingContent.closest('.thinking-block');
                    if (thinkingBlock && !thinkingBlock.open && aiThinkingContent.textContent === '') {
                        thinkingBlock.open = true;
                    }
                    aiThinkingContent.textContent = data;
                    // Scroll the thinking panel itself to the bottom
                    aiThinkingContent.scrollTop = aiThinkingContent.scrollHeight;
                    // Also scroll the main chat container
                    chatContainer.scrollTop = chatContainer.scrollHeight;
                }
                break;
            case 'complete':
                sendBtn.disabled = false;
                // Mark thinking block as done (stops pulse animation)
                if (aiThinkingContent) {
                    const block = aiThinkingContent.closest('.thinking-block');
                    if (block) {
                        block.setAttribute('data-done', 'true');
                        const label = block.querySelector('.thinking-summary span');
                        if (label) label.textContent = 'Reasoning complete';
                    }
                }
                aiMsgContent = null;
                aiThinkingContent = null;
                break;
            case 'error':
                handleError(data);
                break;
        }
    };

    progressContainer.style.display = 'block';
    worker.postMessage({ type: 'load', data: { isWebGPUAvailable } });
}

/**
 * Handles the state transition when the AI model is fully loaded and ready to accept inputs.
 * 
 * @function handleReady
 */
function handleReady() {
    progressBar.style.width = '100%';
    progressLabel.textContent = '100%';
    statusText.textContent = `Agent Ready (${isWebGPUAvailable ? 'WebGPU' : 'CPU'})`;
    statusDot.classList.add('active');
    if (isWebGPUAvailable) statusDot.style.background = '#10b981';
    
    sendBtn.disabled = false;
    setTimeout(() => {
        progressContainer.style.display = 'none';
    }, 1000);
}

/**
 * Handles errors reported by the AI worker and updates the UI accordingly.
 * 
 * @function handleError
 * @param {string} error - The error message.
 */
function handleError(error) {
    console.error('AI Error:', error);
    statusText.textContent = 'Error occurred';
    statusDot.style.background = '#ef4444';
    if (aiMsgContent) aiMsgContent.textContent = 'Error: ' + error;
    sendBtn.disabled = false;
}

/**
 * Adds a new message bubble to the chat container.
 * 
 * @function addMessage
 * @param {string} role - The role of the sender ('user' or 'ai').
 * @param {string} text - The text content of the message.
 * @param {string|null} [imageSrc=null] - An optional image source URL to include in the message.
 * @returns {HTMLElement} The created DOM element containing the message content.
 */
function addMessage(role, text, imageSrc = null) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}`;
    let contentHtml = '';
    if (imageSrc) contentHtml += `<img src="${imageSrc}" class="message-image" />`;

    // For AI messages, add a collapsible thinking block container
    if (role === 'ai') {
        contentHtml += `
          <details class="thinking-block" id="thinking-block-${Date.now()}">
            <summary class="thinking-summary">
              <svg class="thinking-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>
              <span>Thinking...</span>
            </summary>
            <div class="thinking-content"></div>
          </details>
        `;
    }

    // Render markdown for both AI and User messages
    const renderedContent = text ? marked.parse(text) : (role === 'ai' ? '...' : '');
    contentHtml += `<div class="message-content">${renderedContent}</div>`;

    msgDiv.innerHTML = contentHtml;
    chatContainer.appendChild(msgDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;

    // Return both thinking and answer content refs
    const thinkingEl = msgDiv.querySelector('.thinking-content') || null;
    const answerEl = msgDiv.querySelector('.message-content');
    return { answerEl, thinkingEl, msgDiv };
}

/**
 * Event listener for when an image is selected by the user.
 * Reads the image file and displays a preview.
 */
imageUpload.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
        currentImage = e.target.result;
        imagePreview.src = currentImage;
        previewContainer.style.display = 'block';
    };
    reader.readAsDataURL(file);
});

/**
 * Event listener for removing the currently selected image.
 */
removeImageBtn.addEventListener('click', () => {
    currentImage = null;
    imagePreview.src = '';
    previewContainer.style.display = 'none';
    imageUpload.value = '';
});

/**
 * Event listener for dynamic textarea resizing.
 */
userInput.addEventListener('input', () => {
    userInput.style.height = 'auto';
    userInput.style.height = userInput.scrollHeight + 'px';
});

/**
 * Handles sending a message to the AI Worker.
 * Prepares the UI, locks the send button, and sends the payload.
 * 
 * @async
 * @function handleSend
 */
async function handleSend() {
    const text = userInput.value.trim();
    if (!text && !currentImage) return;

    const savedImage = currentImage;
    addMessage('user', text, savedImage);
    const aiRefs = addMessage('ai', '');
    aiMsgContent = aiRefs.answerEl;
    aiThinkingContent = aiRefs.thinkingEl;
    
    userInput.value = '';
    userInput.style.height = 'auto';
    sendBtn.disabled = true;
    currentImage = null;
    previewContainer.style.display = 'none';
    imageUpload.value = '';

    worker.postMessage({ 
        type: 'generate', 
        data: { text, imageSrc: savedImage } 
    });
}

/**
 * Event listener for the send button click.
 */
sendBtn.addEventListener('click', handleSend);

/**
 * Event listener to allow sending messages by pressing the Enter key.
 */
userInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSend();
    }
});

// Start application initialization
init();
