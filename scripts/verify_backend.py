import sys
sys.path.insert(0, '.')
from backend.app.main import app
print('Backend app imported OK')
print('Routes:')
for r in app.routes:
    if hasattr(r, 'path'):
        print(f'  {r.path}')
