import json
import time
import sys
from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_RECENT

def crawl_absolute_maximum_comments(urls, output_json="youtube_maximized_data.json"):
    """
    Crawls comments using SORT_BY_RECENT to maximize item recovery 
    and avoid algorithmic comment truncation.
    """
    downloader = YoutubeCommentDownloader()
    all_scraped_data = {}

    print(f"Starting thorough data collection for {len(urls)} video(s)...\n")

    for index, url in enumerate(urls, start=1):
        print(f"[{index}/{len(urls)}] Target URL: {url}")
        all_scraped_data[url] = []
        item_count = 0
        
        try:
            # SWITCHED TO SORT_BY_RECENT: Extracts chronologically to maximize data recovery
            comments_generator = downloader.get_comments_from_url(url, sort_by=SORT_BY_RECENT)
            
            while True:
                try:
                    # Fetch next comment safely from the generator stream
                    comment = next(comments_generator)
                    
                    cid = comment.get("cid")
                    is_reply = comment.get("reply", False)
                    parent_id = cid.split('.')[0] if (is_reply and cid and '.' in cid) else None
                    
                    parsed_item = {
                        "comment_id": cid,
                        "parent_comment_id": parent_id,
                        "is_reply": is_reply,
                        "text": comment.get("text"),
                        "author": comment.get("author"),
                        "time_published": comment.get("time"),
                        "likes": comment.get("votes"),
                        "is_heart_by_creator": comment.get("heart"),
                    }
                    
                    all_scraped_data[url].append(parsed_item)
                    item_count += 1
                    
                    # Print progress in-place to keep track of the crawl status
                    sys.stdout.write(f"\r  -> Retrieved {item_count} items down from YouTube servers...")
                    sys.stdout.flush()
                    
                except StopIteration:
                    # The stream naturally completed and reached the absolute end
                    print(f"\n  -> Success! Reached the absolute end of the visible stream.")
                    break
                except Exception as stream_err:
                    # Catch temporary connection hiccups during pagination tokens
                    print(f"\n  -> Minor connection hiccup encountered: {stream_err}. Retrying stream...")
                    time.sleep(2)
                    continue
            
            print(f"--> Extraction finalized. Total visible items captured: {item_count}\n")
            time.sleep(2.5)  # Cooldown safety window before the next video
            
        except Exception as e:
            print(f"\n--> Failed to establish stream wrapper for this video: {e}\n")
            
    # Save the thorough output payload safely to a file
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(all_scraped_data, f, ensure_ascii=False, indent=4)
        
    print(f"All captured records safely compiled inside '{output_json}'.")

if __name__ == "__main__":
    # Insert your specific video link here

    target_video_urls = [
        "https://youtu.be/7POMit8jnDA"
        "https://youtu.be/maMknY6RN_E",
        "https://youtu.be/Ph-p8Qw-vrE",
        "https://youtube.com/shorts/UW9hT6lPErU?si=ywDkOfKQmYkGthWI",
        "https://youtu.be/Ow73JW1KIFI",
        "https://youtu.be/x-zqI-fVFcE",
        "https://youtu.be/LYcu8FG7nNI",
        "https://youtu.be/6gzkgLMX3Z0",
        "https://youtu.be/wW-3c2VkREo",
        "https://youtu.be/T4QDl4p_6j4",
        "https://youtu.be/QRxHMdfQRZo",
        "https://youtube.com/shorts/cegkocBBD-Y?si=MLiitrTEr1KfKB4A",
        "https://youtube.com/shorts/464uVSsYNz8?si=qooD3QGL7-1KVm2W",
        "https://youtube.com/shorts/U9SIu1D2JsM?si=LA1NFq7eMavKHCJm",
        "https://youtube.com/shorts/M8DqMWU7ODk?si=iVs3fLb-uoccvhb5",
        "https://youtube.com/shorts/HvuH-Sm2Zas?si=z9oQNgVOmt73YIJr",
        "https://youtube.com/shorts/dly1Ps85bHg?si=BdqiwkJmFWsS6sh7",
        "https://youtube.com/shorts/o3lNmUTdgm0?si=ohzoedwh-enrd0N4",
        "https://youtube.com/shorts/bHMibHEvRF8?si=5xbM4eu_svfGHfhs",
        "https://youtube.com/shorts/00p5vPMxcpA?si=CQPTp6XQp9wn8yvR",
        "https://youtube.com/shorts/B1v9hbsnhjI?si=XwdGJY21Xk_jIG-w",
        "https://youtu.be/z4AbBljkhdQ",
        "https://youtu.be/MaxffpAE-pU",
        "https://youtu.be/Tv1ZiZuflv4",
        "https://youtu.be/CoEkSBOx7jI",
        "https://youtu.be/ZOeZgHllaDM",
        "https://youtu.be/qN3axfU1Geo",
        "https://youtu.be/JjrfL92Omxs",
        "https://youtu.be/otg9aI27s-E",
        "https://youtu.be/XNB2BkXp5GE",
        "https://youtu.be/-sE8WWZJt4w",
        "https://youtu.be/Rs-miWZ-gBI",
        "https://youtu.be/3bLjchE793s",
        "https://youtu.be/wx3pe8j0aN0",
        "https://youtu.be/8S9iFCfwJSs",
        "https://youtu.be/C-85KXyUe-c",
        "https://youtu.be/C-85KXyUe-c",
        "https://youtu.be/vVat67AXiFA"
    ]
    
    crawl_absolute_maximum_comments(target_video_urls)
