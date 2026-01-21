import os
import subprocess
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pytubefix import YouTube

load_dotenv()
client = OpenAI()

def download_audio_with_pytubefix(url: str, out_dir: Path) -> Path:
    yt = YouTube(url)
    
    stream = yt.streams.get_audio_only()
    downloaded = stream.download(output_path=str(out_dir), filename="audio_source")
    return Path(downloaded)

def convert_to_wav_16k_mono(input_path: Path, out_dir: Path) -> Path:
    
    output_path = out_dir / "audio_16k_mono.wav"
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-ac", "1",
        "-ar", "16000",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_path

def transcribe_whisper_1(audio_path: Path) -> str:
    with audio_path.open("rb") as f:
        text = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="text",
        )
    return text if isinstance(text, str) else str(text)

def main():
    import sys
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Defina OPENAI_API_KEY no .env.")

    if len(sys.argv) < 2:
        print("Uso: python mvp_transcribe.py <URL_YOUTUBE>")
        sys.exit(1)

    url = sys.argv[1].strip()

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        source_audio = download_audio_with_pytubefix(url, td)
        wav_audio = convert_to_wav_16k_mono(source_audio, td)

        transcript = transcribe_whisper_1(wav_audio)

        mensagens = [{'role': 'system', 'content': 'Você é um assistente que ajuda a resumir transcrições de vídeos.'},
        {'role': 'user', 'content': f'Por favor, resuma a seguinte transcrição de vídeo.Utilize Markdown na resposta:\n\n{transcript}'}]

        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=mensagens,
            max_tokens=500,
            temperature=0.7,
        )

        mensagens.append({'role': 'assistant', 'content': response.choices[0].message.content})

        summarize_ia = response.choices[0].message.content

        Path("ResumoIA.txt").write_text(summarize_ia, encoding="utf-8")

    Path("transcript.txt").write_text(transcript, encoding="utf-8")
    print(transcript)
    print("\nSalvo em: transcript.txt")

if __name__ == "__main__":
    main()
