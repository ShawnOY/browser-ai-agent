import './style.css'
import { marked } from 'marked'

// DOM Elements
const chatContainer = document.getElementById('chat-container');
const userInput = document.getElementById('user-input');
const sendBtn = document.getElementById('send-btn');
const imageUpload = document.getElementById('image-upload');
const imagePreview = document.getElementById('image-preview');
const previewContainer = document.getElementById('preview-container');
const removeImageBtn = document.getElementById('remove-image');
const statusText = document.getElementById('status-text');
const statusDot = document.getElementById('status-dot');
const progressBar = document.getElementById('progress-bar');
const progressLabel = document.getElementById('progress-label');
const progressContainer = document.getElementById('progress-container');

// Worker & State
let worker;
let currentImage = null;
let aiMsgContent = null;
let isWebGPUAvailable = false;

// Progress Tracking
const fileProgress = new Map();
let lastProgress = 0;
const ESTIMATED_TOTAL_BYTES = 2.5 * 1024 * 1024 * 1024;

/**
 * Check WebGPU Support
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
 * Update UI Progress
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
 * Initialize Worker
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
            case 'complete':
                sendBtn.disabled = false;
                break;
            case 'error':
                handleError(data);
                break;
        }
    };

    progressContainer.style.display = 'block';
    worker.postMessage({ type: 'load', data: { isWebGPUAvailable } });
}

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

function handleError(error) {
    console.error('AI Error:', error);
    statusText.textContent = 'Error occurred';
    statusDot.style.background = '#ef4444';
    if (aiMsgContent) aiMsgContent.textContent = 'Error: ' + error;
    sendBtn.disabled = false;
}

/**
 * UI Message Helpers
 */
function addMessage(role, text, imageSrc = null) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}`;
    let contentHtml = '';
    if (imageSrc) contentHtml += `<img src="${imageSrc}" class="message-image" />`;
    
    // Render markdown for both AI and User messages
    const renderedContent = text ? marked.parse(text) : (role === 'ai' ? '...' : '');
    contentHtml += `<div class="message-content">${renderedContent}</div>`;
    
    msgDiv.innerHTML = contentHtml;
    chatContainer.appendChild(msgDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;
    return msgDiv.querySelector('.message-content');
}

/**
 * Event Listeners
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

removeImageBtn.addEventListener('click', () => {
    currentImage = null;
    imagePreview.src = '';
    previewContainer.style.display = 'none';
    imageUpload.value = '';
});

userInput.addEventListener('input', () => {
    userInput.style.height = 'auto';
    userInput.style.height = userInput.scrollHeight + 'px';
});

async function handleSend() {
    const text = userInput.value.trim();
    if (!text && !currentImage) return;

    const savedImage = currentImage;
    addMessage('user', text, savedImage);
    aiMsgContent = addMessage('ai', '');
    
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

sendBtn.addEventListener('click', handleSend);
userInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSend();
    }
});

// Start
init();
