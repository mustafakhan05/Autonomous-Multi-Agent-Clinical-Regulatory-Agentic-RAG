import re
with open(r'C:\Users\javai\Desktop\CEPlab\CEP\datasets\golden_evaluation\golden_dataset.py', 'r') as f:
    content = f.read()

# Count all self.entries.append( EvaluationEntry( calls
matches = re.findall(r'self\.entries\.append\(EvaluationEntry\(', content)
print(f'Total EvaluationEntry append calls: {len(matches)}')

# Count by category
single_hop = len(re.findall(r'question_category=\"single_hop\"', content))
multi_hop = len(re.findall(r'question_category=\"multi_hop\"', content))
temporal = len(re.findall(r'question_category=\"temporal\"', content))
unanswerable = len(re.findall(r'question_category=\"unanswerable\"', content))

print(f'single_hop category: {single_hop}')
print(f'multi_hop category: {multi_hop}')
print(f'temporal category: {temporal}')
print(f'unanswerable category: {unanswerable}')
print(f'Total by category: {single_hop + multi_hop + temporal + unanswerable}')