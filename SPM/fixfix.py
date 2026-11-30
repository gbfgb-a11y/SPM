
import os

files = [
    'train_fundamental.py',
    'train_sector.py', 
    'train.py',
    'inference.py',
    'backtest.py',
]

PATCH = 'import sys, os\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n'

for fname in files:
    if not os.path.exists(fname):
        print(f'  - {fname} не найден')
        continue
    
    with open(fname, encoding='utf-8') as f:
        lines = f.readlines()
    
    # Убрать все старые патчи
    lines = [l for l in lines if 'sys.path.insert' not in l and 
             l.strip() not in ('import sys, os', 'import sys, os;')]
    
    # Найти позицию для вставки (после from __future__, до остальных импортов)
    insert_at = 0
    for i, line in enumerate(lines):
        if line.strip().startswith('from __future__'):
            insert_at = i + 1
            break
    
    # Вставить патч
    lines.insert(insert_at, PATCH)
    
    with open(fname, 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    print(f'  + {fname} (вставлено на строку {insert_at+1})')

# Проверить __init__.py
for d in ['data', 'models']:
    init = os.path.join(d, '__init__.py')
    if not os.path.exists(init):
        os.makedirs(d, exist_ok=True)
        open(init, 'w').close()
        print(f'  + создан {init}')
    else:
        print(f'  = {init} уже есть')

print('Готово')
