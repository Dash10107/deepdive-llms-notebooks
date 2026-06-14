import os
import re
import sys
from urllib.parse import unquote

def check_relative_links():
    broken_links = 0
    workspace = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    
    # Regex for markdown links: [text](link)
    # Matches relative links starting with ./ or ../ or a subdirectory/file, but ignores http, https, mailto, and anchor links (#anchor)
    link_pattern = re.compile(r'\[([^\]]+)\]\((?!http|https|mailto|#)([^)]+)\)')

    for root, dirs, files in os.walk(workspace):
        # Skip git and hidden files
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for file in files:
            if not (file.endswith('.md') or file.endswith('.ipynb')):
                continue
                
            filepath = os.path.join(root, file)
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                
            matches = link_pattern.findall(content)
            for text, link in matches:
                # Remove query params or hashes (e.g. #L12-L15 or ?branch=main) and unquote URL-encoded chars (e.g. %26 -> &)
                link_clean = unquote(link.split('#')[0].split('?')[0])
                if not link_clean:
                    continue
                
                # Check if it's a relative path in workspace
                file_dir = os.path.dirname(filepath)
                # Resolve relative to current file's directory
                target_path = os.path.abspath(os.path.join(file_dir, link_clean))
                
                if not os.path.exists(target_path):
                    print(f"Error: Broken link in {os.path.relpath(filepath, workspace)}: Target '{link_clean}' (resolved to '{os.path.relpath(target_path, workspace)}') does not exist.")
                    broken_links += 1

    if broken_links > 0:
        print(f"\nTotal broken links: {broken_links}")
        sys.exit(1)
    else:
        print("\nSuccess: All relative links verified successfully!")
        sys.exit(0)

if __name__ == '__main__':
    check_relative_links()
