"""Fix golden_dataset.py broken question/expected_answer lines."""

path = r'C:\Users\javai\Desktop\CEPlab\CEP\datasets\golden_evaluation\golden_dataset.py'

with open(path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

fixed = []
for line in lines:
    stripped = line.lstrip()
    # Fix question "text" -> question="text" (when missing = sign)
    if stripped.startswith('question ') and not stripped.startswith('question='):
        # Replace the first 'question ' with 'question='
        new_line = 'question=' + stripped[8:]  # stripped[8] is the first char after 'question '
        fixed.append(new_line + '\n')
    elif stripped.startswith('expected_answer ') and not stripped.startswith('expected_answer='):
        new_line = 'expected_answer=' + stripped[16:]
        fixed.append(new_line + '\n')
    else:
        fixed.append(line)

with open(path, 'w', encoding='utf-8') as f:
    f.writelines(fixed)

print('Fixed syntax issues in golden_dataset.py')