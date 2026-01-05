from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
import time
import pandas as pd
from datetime import datetime


options = Options()
options.add_argument("--start-maximized")
driver = webdriver.Chrome(options=options)

driver.get("https://www.magicbricks.com/new-projects-Chennai")
time.sleep(10)  
data = []
seen_projects = set()

MAX_SCROLLS = 6
SCROLL_PAUSE = 3
last_card_count = 0

print("Starting scroll + extraction...")

for scroll in range(MAX_SCROLLS):
    try:
        cards = driver.find_elements(By.CLASS_NAME, "projdis__prjcard")
        print(f"Scroll {scroll+1} → cards visible: {len(cards)}")

        # Stop if no new cards loaded
        if len(cards) == last_card_count:
            print("No new cards loaded. Stopping scroll.")
            break

        last_card_count = len(cards)

        for card in cards:
            try:
                txt_sec = card.find_element(By.CLASS_NAME, "mghome__prjblk__txtsec")
                project_name = txt_sec.find_element(By.TAG_NAME, "h2").text.strip()

                if project_name in seen_projects:
                    continue

                locality = txt_sec.find_element(
                    By.CLASS_NAME, "mghome__prjblk__locname"
                ).text.strip()

                price = txt_sec.find_element(
                    By.CLASS_NAME, "mghome__prjblk__price"
                ).text.strip()

                bhk = txt_sec.find_element(
                    By.CLASS_NAME, "mghome__prjblk__bhk"
                ).text.strip()

                data.append({
                    "city": "Chennai",
                    "project_name": project_name,
                    "locality": locality,
                    "price": price,
                    "bhk": bhk,
                    "scraped_date": datetime.now().strftime("%Y-%m-%d")
                })

                seen_projects.add(project_name)
                print(f"Extracted: {project_name}")

            except Exception as card_error:
                print("Skipping one card:", card_error)
                continue

        # Safe scroll
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(SCROLL_PAUSE)

    except Exception as scroll_error:
        print("Scroll failed:", scroll_error)
        break

driver.quit()

df = pd.DataFrame(data)
df.to_csv("../data/new_projects.csv", index=False)

print("\nScraping completed successfully")
print("Total unique projects:", len(df))
