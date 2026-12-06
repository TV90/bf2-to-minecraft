"""Build native Java Edition worlds from original maps using local BF2-format source files."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))

def main():
    parser=argparse.ArgumentParser(description=__doc__); groups=parser.add_subparsers(dest='stage',required=True)
    p=groups.add_parser('extract');p.add_argument('--mod',type=Path,required=True,help='Source directory for your own original map');p.add_argument('--level',required=True)
    p.add_argument('--reference',type=Path,required=True)
    p=groups.add_parser('build');p.add_argument('--reference',type=Path,required=True);p.add_argument('--world',type=Path,required=True);p.add_argument('--name',required=True);p.add_argument('--scale',type=float,default=1.4);p.add_argument('--sea',type=int,default=32);p.add_argument('--biome',choices=('native','deep-green'),default='native');p.add_argument('--game-jar',type=Path)
    p=groups.add_parser('verify');p.add_argument('--world',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p=groups.add_parser('blueprints');p.add_argument('--reference',type=Path,required=True);p.add_argument('--world',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.stage=='extract':
        from extract import extract
        extract(args.mod,args.level,args.reference)
    elif args.stage=='build':
        from convert import build
        build(args.reference,args.world,args.name,args.scale,args.sea,args.biome,args.game_jar)
    elif args.stage=='blueprints':
        from blueprints import export
        export(args.reference,args.world,args.out)
    else:
        from verify import verify
        verify(args.reference,args.world)
if __name__=='__main__':main()
