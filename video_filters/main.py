import fractions
import time
import av
import argparse
import logging
import numpy as np
from PIL import Image
import traceback
from uuid import uuid4
import aiortc
from dotenv import load_dotenv

from utils import create_user, open_browser

import asyncio
import os

from getstream.stream import Stream
from getstream.video import rtc
from aiortc.contrib.media import MediaPlayer, MediaRelay

# from filter import VideoFilter
from stylizer import VideoStylizer

# Configure logging for the Stream SDK
logging.basicConfig(level=logging.ERROR)

class FilterVideoTrack(aiortc.VideoStreamTrack):

    VIDEO_CLOCK_RATE = 90000
    VIDEO_PTIME = 1 / 3  # 3fps
    VIDEO_TIME_BASE = fractions.Fraction(1, VIDEO_CLOCK_RATE)

    def __init__(self):
        super().__init__()
        # Obtain webcam instance
        options = {"framerate": "30", "video_size": "640x480"}
        self.webcam = MediaPlayer(
            "default:none", format="avfoundation", options=options
        )        
        self.relay = MediaRelay()
        self.source_track = self.relay.subscribe(self.webcam.video, buffered=False)
        self.frame_q = asyncio.Queue()
        self.filter_q = asyncio.Queue()
        self.last_frame = Image.new('RGB', (640, 480), color='black')
        self.recv_source_task = asyncio.create_task(self.recv_source())
        self.process_frame_task = asyncio.create_task(self.process_frame())
        # self.filter = VideoFilter()
        self.stylizer = VideoStylizer()

    async def recv_source(self):
        print("task recv_source started")
        frame_count = 0
        while self.readyState == "live":
            try:
                frame = await asyncio.wait_for(self.source_track.recv(), timeout=1)
                if frame:
                    if args.debug:
                        with open(f"debug/source_image_{frame_count}.png", "wb") as f:
                            frame.to_image().save(f)
                    frame_count += 1
                    self.frame_q.put_nowait(frame)
                    await asyncio.sleep(0.3)
            except asyncio.TimeoutError:
                print("timeout error receiving source frame")
                pass
            except Exception as e:
                print(f"error receiving source frame: {e} - {type(e)} - {traceback.format_exc()}")
                pass
        print("task recv_source finished")

    async def process_frame(self):
        print("task process_frame started")
        frame_count = 0
        while self.readyState == "live":
            try:
                frame = await asyncio.wait_for(self.frame_q.get(), timeout=1)
                if frame:
                    filtered_frame = self.stylizer.stylize(np.asarray(frame.to_image()))
                    if args.debug:
                        with open(f"debug/filtered_image_{frame_count}.png", "wb") as f:
                            Image.fromarray(filtered_frame).save(f)
                    if filtered_frame is not None and filtered_frame.shape[0] > 0 and filtered_frame.shape[1] > 0:
                        self.filter_q.put_nowait(filtered_frame)
                    frame_count += 1
            except asyncio.TimeoutError:
                print("timeout error receiving input frame")
                pass
            except Exception as e:
                print(f"error receiving input frame: {e} - {type(e)} - {traceback.format_exc()}")
                pass
        print("task process_frame finished")

    async def next_timestamp(self) -> tuple[int, fractions.Fraction]:
        if self.readyState != "live":
            raise aiortc.MediaStreamError

        if hasattr(self, "_timestamp"):
            self._timestamp += int(self.VIDEO_PTIME * self.VIDEO_CLOCK_RATE)
            wait = self._start + (self._timestamp / self.VIDEO_CLOCK_RATE) - time.time()
            await asyncio.sleep(wait)
        else:
            self._start = time.time()
            self._timestamp = 0
        return self._timestamp, self.VIDEO_TIME_BASE

    async def recv(self) -> av.frame.Frame:
        try:
            frame = await asyncio.wait_for(self.filter_q.get(), timeout=1)
            if len(frame) > 0:
                self.last_frame = Image.fromarray(frame)
        except asyncio.TimeoutError:
            print("timeout error receiving filteredframe")
            pass
        except Exception as e:
            print(f"error receiving filtered frame: {e} - {type(e)} - {traceback.format_exc()}")
            pass
        pts, time_base = await self.next_timestamp()
        av_frame = av.VideoFrame.from_image(self.last_frame)
        av_frame.pts = pts
        av_frame.time_base = time_base
        if args.debug:
            with open(f"debug/output_image_{pts}.png", "wb") as f:
                self.last_frame.save(f)
        return av_frame

async def main():

    print("Video Filters Example")
    print("=" * 50)

    # Load environment variables
    load_dotenv()

    # Initialize Stream client
    client = Stream.from_env()

    # Create a unique call
    call_id = f"video-filters-example-{str(uuid4())}"
    call = client.video.call("default", call_id)
    print(f"Call ID: {call_id}")

    cam_user_id = f"cam-{str(uuid4())[:8]}"
    create_user(client, cam_user_id, "Video Filter Camera")

    viewer_user_id = f"viewer-{uuid4()}"
    create_user(client, viewer_user_id, "Viewer")
    viewer_token = client.create_token(viewer_user_id, expiration=3600)

    # Create the call
    call.get_or_create(data={"created_by_id": "video-filters-example"})

    try:
        # Join all bots first and add their tracks
        async with await rtc.join(
            call,
            cam_user_id,
        ) as cam_connection:

            open_browser(client.api_key, viewer_token, call_id)
            await asyncio.sleep(5)

            await cam_connection.add_tracks(video=FilterVideoTrack())
            
            await cam_connection.wait()
    except Exception as e:
        print(f"Error: {e} - stacktrace: {traceback.format_exc()}")
    finally:
        # Delete created users
        print("Deleting created users...")
        client.delete_users([cam_user_id, viewer_user_id])

    return None

if __name__ == "__main__":
    # Parse command line arguments
    args_parser = argparse.ArgumentParser(description="AI Security Cam Example")
    args_parser.add_argument(
        "-d", '--debug',
        action='store_true',
        help="Enable debug mode"
    )
    args = args_parser.parse_args()
    if args.debug:
        os.makedirs("debug", exist_ok=True)
    asyncio.run(main())
