"""Deep-green overworld palette, using native 1.20.1 biome data and vanilla blocks."""
from zipfile import ZipFile,ZIP_DEFLATED
import json
PALETTE={'plains':('meadow',0x537C48,0x447342),'forest':('woodland',0x416B42,0x315E3B),'river':('riverbank',0x4B7549,0x386946)}
def key(biome,style):return 'bf2_green:'+PALETTE[biome][0] if style=='deep-green' else 'minecraft:'+biome
def datapack(stage,source):
    if not source or not source.is_file():raise ValueError('Deep-green needs the local Minecraft 1.20.1 game JAR')
    dest=stage/'datapacks'/'bf2-deep-green.zip';dest.parent.mkdir(exist_ok=True)
    with ZipFile(source) as vanilla,ZipFile(dest,'w',ZIP_DEFLATED) as out:
        version=json.loads(vanilla.read('version.json'))
        if version['world_version']!=3465:raise ValueError('Expected the 1.20.1 client JAR')
        out.writestr('pack.mcmeta',json.dumps({'pack':{'pack_format':version['pack_version']['data'],'description':'BF2 | Deep green grass and foliage'}}))
        for base,(name,grass,leaves) in PALETTE.items():
            biome=json.loads(vanilla.read('data/minecraft/worldgen/biome/'+base+'.json'))
            biome['effects'].update(grass_color=grass,foliage_color=leaves)
            out.writestr('data/bf2_green/worldgen/biome/'+name+'.json',json.dumps(biome))
        for name in vanilla.namelist():
            if name.startswith('data/minecraft/tags/worldgen/biome/') and name.endswith('.json'):
                original=json.loads(vanilla.read(name))['values']
                additions=[key(b,'deep-green') for b in PALETTE if 'minecraft:'+b in original]
                if additions:out.writestr(name,json.dumps({'replace':False,'values':additions}))
    return 'file/'+dest.name
