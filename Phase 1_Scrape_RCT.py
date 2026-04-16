# Prompt to GitHub Copilot: "Write code to scrape the HTML table from https://bana290-assignment2.netlify.app/ using requests and BeautifulSoup, parse all rows and headers exactly, and convert the result into a pandas DataFrame named df. Include proper error handling and print the shape of the DataFrame and first 5 rows."

import requests
from bs4 import BeautifulSoup
import pandas as pd

url = "https://bana290-assignment2.netlify.app/"
response = requests.get(url)
response.raise_for_status()  # Ensure successful request
soup = BeautifulSoup(response.text, "html.parser")

# Locate the table
table = soup.find("table")
if not table:
    raise ValueError("Table not found on the page.")

# Extract headers
headers = [th.get_text(strip=True) for th in table.find_all("th")]

# Extract rows
rows = []
for tr in table.find_all("tr")[1:]:  # Skip header row
    cells = [td.get_text(strip=True) for td in tr.find_all("td")]
    if len(cells) == len(headers):
        rows.append(cells)

df = pd.DataFrame(rows, columns=headers)
print("Data scraped successfully.")
print(f"Shape of DataFrame: {df.shape}")
print(df.head())