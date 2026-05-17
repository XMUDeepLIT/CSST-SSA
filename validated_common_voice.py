import os
import csv
import whisper
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

root_dir = '{ENTER_ROOT_DIR_HERE}'  # Replace with the path to your Common Voice dataset root directory
language = '{ENTER_LANGUAGE_HERE}'  # Replace with the desired language code, e.g., 
                                    # 'en' for English, 'es' for Spanish, 'zh-CN' for Chinese
split = '{ENTER_SPLIT_HERE}' # Replace with 'train', 'dev' or 'test'


path = os.path.join(root_dir, language)
print_lock = threading.Lock()
def process_row(row_with_index):
    index, row = row_with_index
    try:
        whisper.load_audio(os.path.join(path, 'clips', row[1]))
        return (index, row, False)
    except Exception as e:
        with print_lock:
            print(f"Broken file: {row[1]}")
        return (index, row, True)

input_file = os.path.join(path, split + '.tsv')
output_file = os.path.join(path, 'validated_' + split + '.tsv')
with open(input_file, 'r', newline='', encoding='utf-8') as infile:
    reader = csv.reader(infile, delimiter='\t')
    header = next(reader)
    rows = list(enumerate(reader))
processed_results = []
with ThreadPoolExecutor() as executor:
    futures = [executor.submit(process_row, row) for row in rows]
    for future in tqdm(as_completed(futures), total=len(rows), desc="Processing rows"):
        processed_results.append(future.result())
processed_results.sort(key=lambda x: x[0])

with open(output_file, 'w', newline='', encoding='utf-8') as outfile:
    writer = csv.writer(outfile, delimiter='\t')
    writer.writerow(header)
    for result in processed_results:
        index, row, discard = result
        if not discard:
            writer.writerow(row)