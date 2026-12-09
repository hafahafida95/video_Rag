# VideoRAG

VideoRAG is an interactive application for searching inside a video using natural language, images, or voice.

The program extracts frames from a video, converts each frame into a numerical embedding with **SigLIP2**, and stores those embeddings in a **Chroma** vector database. It can then compare a text question or a reference image with every indexed frame and open the video at the most relevant timestamp.

Built with [Streamlit](https://streamlit.io/) and designed as a local AI project.

## Features

- **Text search:** Describe a scene in English, for example `a technician repairing a machine`.
- **Image search:** Upload an image and find visually similar frames.
- **Voice search:** Record a question or upload an audio file.
- **Automatic transcription and translation:** Uses Whisper to convert spoken questions into English before searching.
- **Video playback:** Displays the matching frames and opens the video at the selected timestamp.
- **Image verdict:** Classifies an uploaded image as `YES`, `CLOSE`, or `NO`.
- **Persistent indexing:** Extracted frames and embeddings remain available in a local Chroma database.
- **One-video workflow:** Uploading a new video replaces the previous video's index.

## How it works

1. A video is uploaded or selected.
2. OpenCV extracts one frame every second.
3. SigLIP2 converts the frames into embeddings.
4. Chroma stores the embeddings and frame timestamps.
5. A text or image query is converted into a vector in the same embedding space.
6. Chroma finds the closest frames by cosine similarity.
7. Streamlit displays the results and lets the user jump directly to the matching moment.

For voice search, Whisper first transcribes the audio in the spoken language and translates it into English.

## Technologies

- **Python 3.14**
- **Streamlit** for the web interface
- **SigLIP2 / OpenCLIP** for text-to-image and image-to-image embeddings
- **Chroma** for vector storage and similarity search
- **OpenCV** for video frame extraction
- **PyAV** for audio decoding
- **Whisper** for speech transcription and translation
- **PyTorch** for model inference
- **uv** for dependency and environment management

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- Enough disk space for the Python environment and AI models
- Internet access during the first model download

A CUDA-compatible GPU is optional. The application uses CUDA automatically when available and otherwise falls back to CPU.

## Installation

Clone the repository and enter the project directory:

```bash
git clone <your-github-repository-url>
cd videorag
```

Install the dependencies:

```bash
uv sync
```

## Running the application

Start the Streamlit interface:

```bash
uv run streamlit run app.py
```

On Windows, you can alternatively double-click:

```text
lancer_videorag.bat
```

Then open the address displayed by Streamlit, usually:

```text
http://localhost:8501
```

## Using VideoRAG

1. Upload a video from the left sidebar.
2. Click **Indexer la vidéo** if indexing does not start automatically.
3. Choose one of the search modes:
   - **Recherche par texte**
   - **Recherche par image**
   - **Recherche par la voix**
4. Select a retrieved frame to play the video from that moment.

The app accepts:

- Videos: `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`
- Images: `.jpg`, `.jpeg`, `.png`, `.webp`
- Audio: `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.webm`

## Default models

| Task | Model |
|---|---|
| Vision and text embeddings | `ViT-B-16-SigLIP2` with WebLI weights |
| Speech transcription and translation | `openai/whisper-small` |
| Vector database | Chroma with cosine similarity |

The models are downloaded by their respective libraries on first use.

## Command-line tools

The project also contains standalone Python scripts:

```bash
# Index the currently selected video
uv run python video_indexer.py

# Run a sample text search
uv run python video_retriever.py

# Transcribe and translate an audio file
uv run python whisper_utils.py your_audio.wav
```

## Project structure

```text
videorag/
├── app.py                # Streamlit user interface
├── siglip_utils.py       # SigLIP2 model loading and embeddings
├── video_indexer.py      # Video frame extraction and Chroma indexing
├── video_retriever.py    # Text and image similarity search
├── whisper_utils.py      # Speech transcription and translation
├── lancer_videorag.bat   # Windows launcher
├── pyproject.toml        # Project dependencies
└── data/
    ├── videos/           # Uploaded and default videos
    ├── frames/           # Extracted video frames
    ├── chroma_db/        # Persistent vector database
    └── video_courante.txt
```

## Configuration

The main settings can be modified in the source files:

- Frame extraction interval: `INTERVALLE = 1.0` in `video_indexer.py`
- Maximum saved frame size: `MAX_SIDE = 640` in `video_indexer.py`
- Embedding batch size: `BATCH_SIZE = 16` in `video_indexer.py`
- Whisper model: `WHISPER_MODEL` in `whisper_utils.py`
- SigLIP2 model: `SIGLIP_MODEL` and `SIGLIP_PRETRAINED` in `siglip_utils.py`
- Default video: `VIDEO_PATH` in `video_indexer.py`

## Limitations

- Video search currently supports one video at a time.
- The database is replaced when a different video is uploaded.
- Text search is best suited to short, descriptive phrases in English.
- Search quality depends on the extracted frame rate, model accuracy, and similarity thresholds.
- Processing time is higher on CPU and for longer videos.

## License

Add a license file if you plan to publish or reuse this project. This README does not grant any additional rights over third-party models or libraries.