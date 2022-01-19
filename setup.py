from setuptools import setup, Extension
from Cython.Build import cythonize
import os
import glob

eca = ['-O3', '-Wunused-variable','-Wunused-function', '-std=c++20']
eca = ['-O0', '-std=c++20'] # TODO Development
ld = ['/usr/local/lib/']
compdir = {'boundscheck': False, 'nonecheck': False, 'wraparound': False, 'cdivision': True, 
           'profile': False, 'infer_types': False, 'binding': False, 'language_level' : '3',
           'warn.maybe_uninitialized' : 'True'}

eca += []
ela = ['-lmpfr','-lgmp','-lmpc']
allPaths = sorted(glob.glob('.' + '/openConv/**/*.pyx', recursive=True))

# Get all *.pyx and compile. Easier than listing everything explicitly.
extensions = []
for path in allPaths:
    extensions.append(Extension(os.path.splitext(path)[0][2:].replace('/', '.'), sources = [path], 
        extra_compile_args = eca, extra_link_args = ela, library_dirs = ld, language = 'c++'))


vers = '0.4'
setup(name = 'openConv',
      version = vers,
      packages = ['openConv',
                  'openConv.abel',
#                  'openConv.hankel',
#                  'openConv.conv',
                  'openConv.utility'],
      package_data = {'openConv': ['*.pxd','coeffs/*'],
                      'openConv.abel': ['*.pxd'],
#                      'openConv.hankel': ['*.pxd'],
#                      'openConv.conv': ['*.pxd'],
                      'openConv.utility': ['*.pxd']},
      ext_modules = cythonize(extensions, compiler_directives = compdir, nthreads = 4),
      include_dirs = ['openConv'],
      zip_safe = False  # Need this in for *.pxd to be usable from outside
     )

logoArt = """

                             ___             
          ___ _ __  ___ _ _ / __|___ _ ___ __
         / _ \ '_ \/ -_) ' \ (__/ _ \ ' \ V /
         \___/ .__/\___|_||_\___\___/_||_\_/ 
             |_|                             
                                  
              
openConv """+vers+"""  Copyright (C) 2017-2021  Oliver Sebastian Haas
                                             
"""
print(logoArt)

#if input('Do you want to do the recommended precalculations (e.g. end correction coefficients)? [Y/n] ') == 'Y':
#    print('TODO')
#if input('Do you want to run the unittests? [Y/n] ') == 'Y':
#    print('TODO')
     
