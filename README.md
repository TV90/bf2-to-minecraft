# Minecraft 地图制作与精修

`$bf2-to-minecraft` 是一套 Codex 技能和命令行脚本，用于自制地图的地形、构件、道路、植被和 Minecraft 存档验收。目标版本为 Minecraft Java 1.20.1。输入地形、贴图、蓝图和存档由使用者在本机提供。详细工作顺序见 [技能说明](SKILL.md)。

## 安装

从有仓库访问权限的设备克隆。放到 Codex 技能目录后，重新开启会话即可调用 `$bf2-to-minecraft`。也可把仓库放在任意目录，直接运行其中的脚本。

**Windows PowerShell**

```powershell
git clone https://github.com/TV90/bf2-to-minecraft.git "$env:USERPROFILE/.codex/skills/bf2-to-minecraft"
Set-Location "$env:USERPROFILE/.codex/skills/bf2-to-minecraft"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B scripts/check_urban.py
```

**Linux 和 macOS**

```bash
git clone https://github.com/TV90/bf2-to-minecraft.git "$HOME/.codex/skills/bf2-to-minecraft"
cd "$HOME/.codex/skills/bf2-to-minecraft"
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B scripts/check_urban.py
```

使用 `CODEX_HOME` 的设备，将克隆目标改到对应的 `skills` 目录。后续示例中的 `python` 指向该虚拟环境。回归脚本使用临时构造的方块场景，检查陡坡、地下室、标线、朝向和步行动线。

## 自制网格与地图

`scripts/bfmap.py` 的 `extract` 读取本地自制地图的 BF2 格式输入，`build` 将地形、道路和构件写成新存档，`verify` 负责读回校验。命令所需路径通过参数传入。

若要栅格化自有网格，先编译一次 `scripts/raster.cpp`。以下命令在仓库根目录执行。

```text
Windows（Visual Studio x64 Native Tools）
cl /nologo /O2 /EHsc /LD /std:c++17 scripts\raster.cpp /link /OUT:scripts\raster.dll

Linux
c++ -std=c++17 -O3 -shared -fPIC scripts/raster.cpp -o scripts/raster.so

macOS
c++ -std=c++17 -O3 -dynamiclib scripts/raster.cpp -o scripts/raster.dylib
```

```bash
python -B scripts/bfmap.py extract --mod ./inputs/custom-mod --level MyOriginalMap --reference ./output/reference
python -B scripts/bfmap.py build --reference ./output/reference --world ./output/world --name "My Original Map"
python -B scripts/bfmap.py verify --reference ./output/reference --world ./output/world
```

自有构件可选用本地 `assets/structures` 中的 Sponge v2 蓝图。目录内放置 `<模板名>.schem`，并在 `anchors.json` 为同名模板登记 `low`、`anchor`（X、Y、Z 坐标）和 `yaw`（度）。自定义群系颜色需要自行提供版本匹配的本机 Java 1.20.1 JAR。

## 既有存档与细节验收

- 保留地表的旧图空心化用 `scripts/retrofit_shell.py`。在 [存档空心化](references/retrofit.md) 中查看高程、地下包络和安装命令。
- 路面、站房、入口、围栏及楼梯的规划与读回检查见 [实地精修与验收](references/field-review.md)。
- 目标服务器的地图 ID、资源、图示和模板核验见 [地图图示与 BFMC 发布](references/bfmc-delivery.md)。
