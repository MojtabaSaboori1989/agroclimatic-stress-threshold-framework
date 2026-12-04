"""Interactive entry point. Run from the extracted package: python launch.py"""
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent

def main():
    print('Agroclimatic stress-threshold framework\n1. Reproduce the article (Finland/Netherlands)\n2. Apply the framework to new data\n3. Run a previously prepared custom workspace')
    choice=input('Choose 1, 2 or 3: ').strip()
    env=os.environ.copy(); env.pop('PAPER2_CUSTOM_WORKSPACE',None)
    if choice=='2': args=['custom_study.py']
    elif choice=='3':
        workspace=input('Prepared workspace folder: ').strip().strip(chr(34))
        stage={'1':'check','2':'pipeline','3':'threshold-checks','4':'validation','5':'exceedance'}[input('Stage: 1=check, 2=pipeline, 3=threshold checks, 4=validation, 5=exceedance [1]: ').strip() or '1']
        args=['custom_study.py','--workspace',workspace,'--stage',stage]
        if stage=='pipeline':
            mode={'1':'FULL_DATA','2':'NESTED_LOYO','3':'BOTH','':'saved'}[input('Mode: 1=FULL_DATA, 2=NESTED_LOYO, 3=BOTH [saved]: ').strip()]
            if mode!='saved': args+=['--mode',mode]
    elif choice=='1':
        country={'1':'Finland','2':'Netherlands','3':'both'}[input('Country: 1=Finland, 2=Netherlands, 3=both [3]: ').strip() or '3']
        stage={'1':'check','2':'pipeline','3':'threshold-checks','4':'validation','5':'exceedance'}[input('Stage: 1=check, 2=pipeline, 3=threshold checks, 4=validation, 5=exceedance [1]: ').strip() or '1']
        args=['run_study.py','--country',country,'--stage',stage]
        if stage=='pipeline':
            mode={'1':'FULL_DATA','2':'NESTED_LOYO','3':'BOTH'}[input('Mode: 1=FULL_DATA, 2=NESTED_LOYO, 3=BOTH [3]: ').strip() or '3'];args+=['--mode',mode]
    else: print('Cancelled.');return
    subprocess.run([sys.executable,str(ROOT/args[0]),*args[1:]],cwd=ROOT,env=env,check=True)

if __name__=='__main__':
    try: main()
    except (KeyError,ValueError,subprocess.CalledProcessError) as exc: sys.exit(f'ERROR: {exc}')
