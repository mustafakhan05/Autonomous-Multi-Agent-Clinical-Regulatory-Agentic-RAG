"""Fix all remaining broken keyword argument lines in golden_dataset.py."""

path = r'C:\Users\javai\Desktop\CEPlab\CEP\datasets\golden_evaluation\golden_dataset.py'

with open(path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

fixed_count = 0
fixed_indices = []

for i, line in enumerate(lines, 1):
    stripped = line.lstrip()
    
    # Check for keyword arguments without = sign
    patterns = [
        (r'^(\s*)supporting_section ', r'\1supporting_section='),
        (r'^(\s*)supporting_doc_id ', r'\1supporting_doc_id='),
        (r'^(\s*)effective_date ', r'\1effective_date='),
        (r'^(\s*)question_category ', r'\1question_category='),
        (r'^(\s*)expected_abstention ', r'\1expected_abstention='),
    ]
    
    new_line = line
    for pattern, replacement in patterns:
        match = re.match(pattern, stripped)
        if match:
            # Replace the pattern in the line
            indent = match.group(1)
            actual_fixed = line.replace(stripped.strip(), indent + stripped.strip().split()[1].split('"')[0] + '="' + stripped.strip().split('"')[1] + '"', 1)
            # Simpler approach: just add = after the keyword
            new_line = re.sub(pattern, replacement, line)
            fixed_count += 1
            fixed_indices.append(i)
            break
    
    if new_line != line:
        lines[i-1] = new_line

with open(path, 'w', encoding='utf-8') as f:
    f.writelines(lines)

print(f"Fixed {fixed_count} lines at indices: {fixed_indices}")
print("Done")