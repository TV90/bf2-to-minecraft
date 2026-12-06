"""Run the local Forge 1.20.1 client against an installed, newly converted single-player save."""
import argparse,subprocess,os,tempfile,time,math,json,base64,sys,threading
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'vendor'))
import nbtlib
from survey_views import refine

def camera_log(stream,path):
    # The native launcher may echo account arguments. Persist only fixed event names.
    markers=(b'logged in with entity id',b'Failed to load registries',b'Exception in server tick loop',b'Stopping server')
    with stream,path.open('ab',buffering=0) as out:
        for line in stream:
            for event in markers:
                if event in line:out.write(event+b'\n')

def saved_view(world,spawn):
    data=nbtlib.load(world/'level.dat')['Data'];player=data.get('Player',{})
    pos=player.get('Pos',[spawn[0]+.5,spawn[1],spawn[2]+.5]);rot=player.get('Rotation',[0,0])
    mode=('survival','creative','adventure','spectator')[int(player.get('playerGameType',data.get('GameType',1)))]
    return ['tp @p '+' '.join(str(float(v)) for v in (*pos,*rot)),'time set '+str(int(data.get('DayTime',6500))),'gamemode '+mode+' @p']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for item in ('game','world','launcher-args','jdk','out'):p.add_argument('--'+item,type=Path,required=True)
    p.add_argument('--encoding',default='utf-8')
    p.add_argument('--cameras',type=Path,help='JSON file with named eye and look coordinates')
    a=p.parse_args();world=a.world.resolve();game=a.game.resolve();out=a.out.resolve()
    if world.parent!=game/'saves':raise ValueError('Selected save must be in the selected client')
    if a.cameras is None:
        meta=json.loads((world/'bf2/layout.json').read_text('utf8'))
        cameras=refine(world,meta)
        spawn=meta['spawn']
    else:
        cameras=json.loads(a.cameras.read_text('utf8'))['cameras']
        labels=[camera['name'] for camera in cameras]
        if (not labels or len(labels)!=len({label.casefold() for label in labels})
                or any(not label or label in {'.','..'} or any(ord(ch)<32 or ch in '/\\:*?"<>|' for ch in label)
                       for label in labels)):
            p.error('Camera names must be distinct, non-empty file names')
        data=nbtlib.load(world/'level.dat')['Data']
        spawn=[int(data['Spawn'+axis]) for axis in 'XYZ']
    out.mkdir(exist_ok=True,parents=True)
    session=out/'frames';session.mkdir(exist_ok=True)
    (session/'survey.log').write_text('','utf8')
    items=saved_view(world,spawn)
    for c in cameras:
        x,y,z=c['eye'];tx,ty,tz=c['look'];yaw=math.degrees(math.atan2(x-tx,tz-z));pitch=math.degrees(math.atan2(y-ty,math.hypot(tx-x,tz-z)))
        items.append(f"{c['name']}\ttp @p {x:.3f} {y-1.62:.3f} {z:.3f} {yaw:.3f} {pitch:.3f}\t{10500 if len(items)==3 else 7500}")
    (session/'camera.tsv').write_text('\n'.join(items)+'\n','utf8')
    bin=a.jdk.resolve()/'bin';rows=a.launcher_args.read_text(a.encoding).splitlines()
    def at(flag):return next(i for i,s in enumerate(rows) if s.strip('"')==flag)
    original=rows[at('--gameDir')+1].strip('"')
    natives=next(game.glob('*-natives'),None)
    if natives:rows=[s.replace(original+'/natives',natives.as_posix()) for s in rows]
    rows[at('--gameDir')+1]='"'+game.as_posix()+'"'
    for f in ('--quickPlayMultiplayer','--quickPlaySingleplayer','--quickPlayRealms'):
        if any(s.strip('"')==f for s in rows):
            i=at(f);del rows[i:i+2]
    rows.extend(['"--quickPlaySingleplayer"','"'+world.name+'"'])
    for k,v in (('--width','1600'),('--height','900')):
        if any(s.strip('"')==k for s in rows):rows[at(k)+1]='"'+v+'"'
    with tempfile.TemporaryDirectory(dir=out) as temp:
        temp=Path(temp)
        subprocess.run([bin/'javac','-encoding','UTF-8','-d',temp,HERE/'PhotoSurvey.java'],check=True)
        jar=temp/'survey.jar'
        subprocess.run([bin/'jar','cfm',jar,HERE/'camera.mf','-C',temp,'PhotoSurvey.class'],check=True)
        rows.insert(0,'"-javaagent:'+jar.as_posix()+'='+base64.urlsafe_b64encode(str(session).encode('utf8')).decode('ascii')+'"')
        args=temp/'launch.args';args.write_text('\n'.join(rows)+'\n',a.encoding)
        env={**os.environ,'ALSOFT_DRIVERS':'null','ALSOFT_LOGLEVEL':'0','ALSOFT_LOGFILE':str(temp/'audio.log')}
        log=out/'photo-game.log';log.write_bytes(b'')
        proc=subprocess.Popen([bin/('javaw.exe' if os.name=='nt' else 'java'),'@'+str(args)],cwd=game,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env)
        logger=threading.Thread(target=camera_log,args=(proc.stdout,log),daemon=True);logger.start()
        time.sleep(4);args.unlink(missing_ok=True)
        print('Local singleplayer survey PID',proc.pid,flush=True)
        code=proc.wait(timeout=660);logger.join()
        status=(session/'survey.log').read_text('utf8')
        if code or 'FINISHED' not in status or any('CAPTURE '+c['name'] not in status for c in cameras):raise RuntimeError('Incomplete native session. See survey.log and photo-game.log')
    print('Native frames',len(cameras),session,flush=True)
if __name__=='__main__':main()
