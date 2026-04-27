# Browser AI Agent

A local, browser-based multimodal AI chat application powered by [Transformers.js](https://huggingface.co/docs/transformers.js). This project runs the `onnx-community/gemma-4-E4B-it-ONNX` model entirely in your local browser, leveraging WebGPU for accelerated inference when available. It supports both text and image inputs (multimodal) directly from your device, ensuring privacy and offline capability.

## Features
- **100% Local Execution**: Runs entirely in the browser using Web Workers.
- **Multimodal Support**: Understands and processes both text and image prompts.
- **WebGPU Accelerated**: Automatically detects and utilizes WebGPU for hardware-accelerated processing, falling back to CPU gracefully if unavailable.
- **Markdown Support**: Renders AI responses using GitHub-flavored markdown.
- **Fully Documented**: The entire codebase is thoroughly documented using JSDoc, with automatic HTML documentation generation built-in.

## Prerequisites
To run or build this project, you will need:
- [Node.js](https://nodejs.org/) (v18 or higher recommended)
- `npm` (Node Package Manager)

## Getting Started

Follow these steps to set up and run the project locally.

### 1. Install Dependencies
First, navigate to the project directory and install the necessary dependencies:
```bash
npm install
```

### 2. Run the Development Server
Start the local Vite development server:
```bash
npm run dev
```
Open your browser and navigate to the local URL provided in the terminal (usually `http://localhost:5173`).

> **Note:** The first time you interact with the agent, it will automatically download the necessary ONNX model files from Hugging Face into your browser's cache. This might take a few minutes depending on your internet speed. A progress bar is provided to track the download.

## Generating Documentation

This project uses **JSDoc** to automatically generate comprehensive API and developer documentation directly from the source code comments.

### How to Generate
To generate or update the documentation, simply run:
```bash
npm run docs
```
This command parses the JSDoc comments inside `main.js` and `worker.js`, and outputs a complete static HTML website into the `docs/` folder.

### How to View the Documentation
After running the generation command, you can view the documentation by opening the newly created `docs/index.html` file in any web browser. 

If you are using VS Code, you can right-click `docs/index.html` and select **Open with Live Server** (if you have the extension installed), or simply double-click the file in your file explorer.

## Project Structure

- `index.html`: The main entry point and UI layout.
- `style.css`: Contains all styling, theme variables, and glassmorphism effects.
- `main.js`: Handles DOM manipulation, user interactions, and communicates with the Web Worker.
- `worker.js`: The Web Worker script that runs Transformers.js, loads the ONNX models, and handles the AI generation logic in the background.
- `docs/`: (Generated) Contains the JSDoc HTML developer documentation.

## Build for Production
To build the application for production deployment, run:
```bash
npm run build
```
This will bundle and minify your code into the `dist/` directory, ready to be hosted on any static file server.

## License

This project is licensed under the MIT License. See the [LICENSE](./LICENSE) file for details.
