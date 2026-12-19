# TensorTribe: Synthetic Dysarthric Speech

Speech recognition works poorly for people with dysarthria (slurred speech caused by conditions such as cerebral palsy or ALS). A large part of the problem is that there is very little dysarthric training data. These notebooks generate synthetic dysarthric speech at a chosen severity and test recognition models on severely dysarthric speakers.

All notebooks run on Kaggle (T4 GPU) with the [TORGO](https://www.kaggle.com/datasets/pranaykoppula/torgo-audio) and LibriSpeech datasets.

## Notebooks

### `dysarthric-speech2.ipynb`: signal-processing simulator
An LPC-based engine (Levinson–Durbin) that adds sluggish articulation, formant centralisation and breathy turbulence to healthy speech. It converted 3,500 LibriSpeech `test-clean` utterances into paired healthy/dysarthric audio, processed in parallel on 4 CPU cores.

### `gan-3.ipynb`: severity-conditioned CycleGAN ([open in Kaggle](https://www.kaggle.com/code/ep25b032/gan-3))
- Trained on TORGO log-mel spectrograms: 5,220 healthy clips vs 2,964 dysarthric clips labelled mild/moderate/severe by speaker.
- Generators: Inception-style residual blocks with **FiLM conditioning** on severity, so one model produces all three levels.
- Training: LSGAN + cycle-consistency + identity losses, with fill-in-frames masking of up to 15% of each segment. 20,000 iterations.
- Text to dysarthric speech: Meta's **MMS-TTS** turns a sentence into healthy speech, the generator converts it, and a **HiFi-GAN** vocoder turns the mel back into audio.
- Also includes a **WORLD-vocoder** (pyworld) alternative that slows the tempo and makes it irregular, lengthens pauses, raises pitch and centralises formants, all scaled by severity.

### `sever-dysarthria-1 (1).ipynb`: recognition on severe speakers
A frozen **Whisper-small** encoder (768-d, 50 frames/s) feeds a character-level **CTC** head. It compares a **LinOSS** (oscillatory state-space) head with a BiGRU baseline. Evaluation is speaker-independent: train on 10 speakers, validate on M04, test on the held-out severe speaker M05.

### Severity-aware recognition app ([open in Kaggle](https://www.kaggle.com/code/sheyamr/dysarthria-ui))
A Gradio app that brings the pieces together. An LDA classifier on WavLM-large (layer 12) embeddings decides whether a recording is severe or not. The recording is then transcribed by WavLM + GRU recognition models trained separately for mild/moderate and severe speech, using a 1,565-word closed vocabulary.

Final trained models: [Google Drive](https://drive.google.com/drive/folders/1uOakYzEU8IdcRg0g4AOjTZKNTaMfhVSf?usp=sharing)

## Stack

PyTorch · Hugging Face Transformers · SpeechBrain · librosa · pyworld · SciPy · scikit-learn · Gradio · Kaggle
