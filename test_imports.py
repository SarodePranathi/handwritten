import sys
try:
    import numpy, tensorflow, pandas
    print('IMPORTS_OK')
except Exception as e:
    print('IMPORT_ERROR', e)
    sys.exit(1)
