# What is the responsibility of this file?
# Our project is an AI Video Assistant.

# Imagine you provide a YouTube meeting recording that is 60 minutes long.

# Can Whisper directly process the original YouTube URL?

# No. First, we need to prepare the audio.

# Our audio_processor.py performs four major tasks:
# 1. Download audio from YouTube.
# 2. Convert audio into WAV format.
# 3. Change audio into the required configuration (mono and 16 kHz).
# 4. Split audio into smaller chunks.

# FFmpeg is a powerful open-source multimedia tool used to process audio and video files. It can:

# -Convert audio/video from one format to another
# -Extract audio from videos
# -Compress media files
# -Cut, merge, or edit videos
# -Record and stream audio/video
# -Change bitrate, resolution, codecs, etc.

# Pydub is a Python library for working with audio files,
# but it doesn't do the actual audio decoding/encoding itself for many formats.
# Pydub calls FFmpeg behind the scenes to read the MP3 file.

# Without FFmpeg:
# WAV files may work.
# MP3, AAC, FLAC, OGG, M4A, and many other formats usually won't work


import yt_dlp  #yt_dlp is a Python library used to download videos or audio from supported websites, including YouTube.

from pydub import AudioSegment #AudioSegment comes from the Pydub library
                                #  It helps us:
                                # - Read audio files.
                                # - Convert audio formats.
                                # - Change audio channels.
                                # - Change sample rates.
                                # - Split audio.
                                # - Export audio.
from pydub.utils import which   #This function helps Python locate external programs such as FFmpeg.


# Connecting FFmpeg with Pydub
AudioSegment.converter = which("ffmpeg")   #FFmpeg: Used for audio and video conversion and processing.
AudioSegment.ffprobe = which("ffprobe")    #FFprobe: Used to inspect media information, such as duration, audio streams and format details.

print("FFMPEG =", AudioSegment.converter)
print("FFPROBE =", AudioSegment.ffprobe)

import os    #The os library helps Python interact with the operating system.

DOWNLOAD_DIR = './downloads'    #Creating the downloads folder
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

def download_youtube_audio(url :str)-> str:  #Downloads audio from a YouTube URL and saves it as an MP3 file.
    output_path = os.path.join(DOWNLOAD_DIR, '%(title)s.%(ext)s')
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': output_path,
        'ffmpeg_location': AudioSegment.converter,  #	Tells yt-dlp where FFmpeg is located

        'postprocessors': [                   #After downloading audio, we perform additional processing.
            {
            'key': 'FFmpegExtractAudio',      #tells yt-dlp to use FFmpeg.
            'preferredcodec': 'mp3',          #converts the downloaded audio into MP3.
            'preferredquality': '192', #kbps
            }
        ],
        "quiet": True, 
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:    #Download the audio
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info).replace('.webm', '.mp3').replace('.m4a', '.mp3')
    return filename

def convert_to_wav(input_path: str) -> str:    #It takes an input MP3 audio file and converts it into a WAV file.
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"    #separates the filename and extension. TEHN ADD .WAN FORMAT TO THE FILENAME
    audio = AudioSegment.from_file(input_path)   #Reads the input audio file (MP3 or any other format) and creates an AudioSegment object.
    audio = audio.set_channels(1)   #Changes stereo audio into mono.
    audio = audio.set_frame_rate(16000)   #Changes the sample rate to 16 kHz.

    audio.export(     #saves the processed audio into a new WAV file at the specified location.
        output_path,
        format="wav"
    )
    print("WAV CREATED:", output_path)
    return output_path

def chunk_audio(wav_path : str, chunk_minutes : int = 10) -> list:   #Splits long audio into smaller chunks., Our default chunk duration is 10 minutes.
    audio = AudioSegment.from_file(wav_path, format="wav")
    chunk_ms = chunk_minutes * 60 * 1000 #Here, we convert the chunk duration from minutes into milliseconds
    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start:start + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)
    return chunks     #Complete audio → Split into smaller segments → Save each segment → Store file paths in a list → Return the list



# process_input()

# This is the main function of the audio processor.

# It:
# - Checks whether the input is a URL or local file.
# - Downloads audio if the input is a URL.
# - Converts audio into WAV.
# - Splits audio into chunks.
# - Returns a list of chunk file paths.

def process_input(source: str) -> list:
    if source.startswith("http://") or source.startswith("https://"):
        
        print("Detected YouTube URL. Downloading audio...")
        mp3_path = download_youtube_audio(source)
        print("Converting MP3 to WAV...")
        wav_path = convert_to_wav(mp3_path)
    else:

        print("Detected local file. Converting to audio...")
        wav_path = convert_to_wav(source)
    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready - {len(chunks)} chunk(s) created.")
    return chunks



# Why do you convert MP3 into WAV?

# You can answer:

# "We download audio from YouTube in MP3 format because it is compressed and requires less storage space.
# Then we convert it into WAV format to prepare consistent audio input for our speech recognition pipeline. 
# During conversion, we configure the sample rate to 16 kHz and convert stereo audio into mono.
# Finally, we split the audio into smaller chunks and pass them to Whisper for transcription