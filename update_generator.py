import re

with open('object_generator.py', 'r') as f:
    content = f.read()

# For every def generate_..., add is_fixed=False,
content = re.sub(r'(def generate_[a-z0-9_]+\(.*?)(\):)', r'\1, is_fixed=False\2', content)

# Replace <freejoint/> with { "" if is_fixed else "<freejoint/>" }
content = content.replace('<freejoint/>', '{"" if is_fixed else "<freejoint/>"}')

with open('object_generator.py', 'w') as f:
    f.write(content)

print("Updated object_generator.py")
