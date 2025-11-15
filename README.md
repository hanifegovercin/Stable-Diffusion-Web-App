# Stable Art Studio: AI Image Generation Web Application

This repository presents a Full-Stack Python and AI application designed to instantly generate high-quality visuals from text-based prompts. It integrates the powerful Stable Diffusion model with a performance-optimized web interface.

## Project Overview

The application utilizes a lightweight **Flask** server to orchestrate the image generation process via the **Stable Diffusion v1.4** model. Generated images are returned to the client in Base64 format for seamless display.

### Frontend Architecture (`templates/index.html`)

The client-side interface is built for a premium, engaging user experience:

* **Design Framework:** Styled using **Tailwind CSS** to achieve a modern, fully responsive, and space-themed aesthetic.
* **Visual Enhancements:** Features dynamic background scene transitions, shooting star effects, and gradient loading states to improve user engagement.
* **User Experience (UX):** Provides smooth state transitions and non-intrusive "Fun Facts" during the generation process to mitigate perceived latency.

### Backend Technology and Performance (`app.py`)

* **Web Framework:** Python **Flask** for serving the API endpoint.
* **AI Model:** **Stable Diffusion v1.4** via the Hugging Face Diffusers library.
* **Performance Optimization:** Configured to leverage **Metal Performance Shaders (MPS)** via PyTorch, ensuring accelerated performance on Apple Silicon (M-series) devices.

## Setup and Execution Guide

Follow these steps to set up and run the project locally.

### 1. Environment and Dependency Installation

It is strongly recommended to use a virtual environment (`venv` or `conda`) to manage project dependencies.

```bash
# Activate the virtual environment (or create it)
source venv/bin/activate 

# Install required Python packages
pip install Flask torch diffusers transformers accelerate pillow
