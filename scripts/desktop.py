"""Windows launcher for the local Ecphory web application."""
import asyncio
import ctypes
import hashlib
import http.client
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HOST, PORT = "127.0.0.1", 8765
EVENT = "Local\\EcphoryQuit-" + hashlib.sha256(str(ROOT).lower().encode()).hexdigest()[:24]


def edge_path():
    for var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        if os.getenv(var):
            exe = Path(os.environ[var]) / "Microsoft/Edge/Application/msedge.exe"
            if exe.is_file():
                return exe
    raise RuntimeError("找不到 Microsoft Edge，请安装 Edge 或使用原来的启动助手.cmd。")


def running():
    client = http.client.HTTPConnection(HOST, PORT, timeout=3)
    try:
        client.request("GET", "/")
        r = client.getresponse()
        if (r.status == 200 and r.getheader("X-CE-Token")
                and b"<title>Ecphory</title>" in r.read(8192)):
            return True
    except ConnectionRefusedError:
        return False
    except (OSError, http.client.HTTPException):
        pass
    finally:
        client.close()
    raise RuntimeError("本机 8765 端口被占用或服务暂时无响应。请稍后再试。")


def window(edge):
    subprocess.Popen([str(edge), f"--app=http://{HOST}:{PORT}/"], cwd=ROOT)


def quit_event():
    create = ctypes.windll.kernel32.CreateEventW
    create.restype = ctypes.c_void_p
    handle = create(None, True, False, EVENT)
    if not handle:
        raise ctypes.WinError()
    return ctypes.c_void_p(handle)


def stop():
    kernel = ctypes.windll.kernel32
    kernel.OpenEventW.restype = ctypes.c_void_p
    handle = kernel.OpenEventW(2, False, EVENT)
    if not handle:
        return False
    try:
        return bool(kernel.SetEvent(ctypes.c_void_p(handle)))
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


async def serve(edge):
    import uvicorn
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ.update(CE_DATA_DIR=str(ROOT / "data"), CE_WORKSPACE_DIR=str(ROOT / "data/workspace"),
                      CE_SAFE_MODE="0", CE_DISABLE_TOKEN_AUTH="0", CE_MANAGED_RESTART="0",
                      CE_SEED_WORKSPACE="0")
    from apps.assistant.api import app
    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=PORT, log_config=None, access_log=False))
    handle = quit_event()

    async def control():
        while not server.started:
            await asyncio.sleep(.1)
        try:
            window(edge)
        except OSError:
            server.should_exit = True
            raise
        while True:
            if ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == 0:
                if app.state.harness._active_runs or app.state.harness._lock.locked():
                    ctypes.windll.kernel32.ResetEvent(handle)
                    await asyncio.to_thread(alert, "还有任务正在运行，请完成后再退出。")
                else:
                    server.should_exit = True
                    return
            await asyncio.sleep(.5)

    task = asyncio.create_task(control())
    try:
        await server.serve()
        if not server.started:
            raise RuntimeError("服务启动失败，请使用启动助手.cmd 检查运行环境。")
    finally:
        task.cancel()
        ctypes.windll.kernel32.CloseHandle(handle)
        try:
            await task
        except asyncio.CancelledError:
            pass


def alert(message):
    ctypes.windll.user32.MessageBoxW(None, message, "Ecphory", 0x40)


def main():
    if "--install" in sys.argv:
        install()
    elif "--stop" in sys.argv:
        if not stop():
            alert("没有由桌面快捷方式启动的后台服务。手动启动的服务请在原窗口按 Ctrl+C 退出。")
    else:
        edge = edge_path()
        if running():
            window(edge)
        else:
            asyncio.run(serve(edge))


def install():
    edge_path()
    python = ROOT / ".venv/Scripts/pythonw.exe"
    if not python.is_file():
        raise RuntimeError("请先运行启动助手.cmd 完成安装。")
    # Use the Windows desktop known folder, including redirected desktops.
    script = r"""
$ErrorActionPreference = 'Stop'
$root = $env:CE_LINK_ROOT
$dest = [Environment]::GetFolderPath('DesktopDirectory')
$entry = Join-Path $root 'scripts\desktop.py'
$python = Join-Path $root '.venv\Scripts\pythonw.exe'
$folder = Join-Path $root 'data'
[void][IO.Directory]::CreateDirectory($folder)
# Keep the source as vectors. Draw each frame at its own scale, with no palette conversion.
$source = @'
<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 320 320">
  <title>Ecphory</title>
  <rect width="320" height="320" rx="90" fill="#212121"/>
  <circle cx="160" cy="105" r="32" fill="white"/>
  <circle cx="105" cy="205" r="32" fill="white"/>
  <circle cx="215" cy="205" r="32" fill="white"/>
</svg>
'@
[IO.File]::WriteAllText((Join-Path $folder 'Ecphory.svg'), $source)
$icon = Join-Path $folder 'Ecphory-HD.ico'
Add-Type -AssemblyName System.Drawing
$art = ([xml]$source).svg
$side = [int]$art.rect.width
$d = 2 * [int]$art.rect.rx
$end = $side - $d
$dark = [Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml($art.rect.fill))
$shape = [Drawing.Drawing2D.GraphicsPath]::new()
$shape.AddArc(0,0,$d,$d,180,90)
$shape.AddArc($end,0,$d,$d,270,90)
$shape.AddArc($end,$end,$d,$d,0,90)
$shape.AddArc(0,$end,$d,$d,90,90)
$shape.CloseFigure()
$sizes = 16,20,24,32,40,48,60,64,72,80,96,120,128,144,160,192,256
$frames = [Collections.Generic.List[byte[]]]::new()
foreach ($n in $sizes) {
    $bmp = [Drawing.Bitmap]::new($n,$n)
    $g = [Drawing.Graphics]::FromImage($bmp)
    $stream = [IO.MemoryStream]::new()
    try {
        $g.SmoothingMode = 'AntiAlias'
        $g.PixelOffsetMode = 'Half'
        $g.ScaleTransform($n/$side,$n/$side)
        $g.FillPath($dark,$shape)
        foreach ($dot in $art.circle) {
            $r = [int]$dot.r
            $g.FillEllipse([Drawing.Brushes]::White,([int]$dot.cx-$r),([int]$dot.cy-$r),2*$r,2*$r)
        }
        $bmp.Save($stream,[Drawing.Imaging.ImageFormat]::Png)
        $frames.Add($stream.ToArray())
    } finally { $stream.Dispose(); $g.Dispose(); $bmp.Dispose() }
}
$dark.Dispose()
$shape.Dispose()
# ICO header, frame directory, then 32-bit PNG payloads. A zero dimension means 256.
$buffer = [IO.MemoryStream]::new()
$writer = [IO.BinaryWriter]::new($buffer)
try {
    $writer.Write([uint16]0)
    $writer.Write([uint16]1)
    $writer.Write([uint16]$frames.Count)
    $offset = 6 + 16 * $frames.Count
    for ($i=0; $i -lt $frames.Count; $i++) {
        $size = $sizes[$i] % 256
        $writer.Write([byte[]]@($size,$size,0,0))
        $writer.Write([uint16]1)
        $writer.Write([uint16]32)
        $writer.Write([uint32]$frames[$i].Length)
        $writer.Write([uint32]$offset)
        $offset += $frames[$i].Length
    }
    foreach ($frame in $frames) { $writer.Write([byte[]]$frame) }
    $writer.Flush()
    [IO.File]::WriteAllBytes($icon,$buffer.ToArray())
} finally { $writer.Dispose(); $buffer.Dispose() }
$ws = New-Object -ComObject WScript.Shell
function New-EcphoryShortcut($path,$suffix) {
    $link = $ws.CreateShortcut($path)
    $arguments = '-I -B "' + $entry + '"' + $suffix
    if ((Test-Path -LiteralPath $path) -and ($link.TargetPath -ne $python -or $link.Arguments -ne $arguments)) {
        throw 'Shortcut name already in use'
    }
    $link.TargetPath = $python
    $link.Arguments = $arguments
    $link.IconLocation = "$icon,0"
    $link.WorkingDirectory = $root
    $link.Save()
}
New-EcphoryShortcut (Join-Path $dest 'Ecphory.lnk') ''
New-EcphoryShortcut (Join-Path $folder '退出 Ecphory 后台.lnk') ' --stop'
"""
    subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"),
                    "-NoProfile", "-NonInteractive", "-Command", script],
                   check=True, env={**os.environ, "CE_LINK_ROOT": str(ROOT)},
                   creationflags=subprocess.CREATE_NO_WINDOW)


if __name__ == "__main__":
    try:
        main()
    except (Exception, SystemExit) as exc:
        message = str(exc) if isinstance(exc, RuntimeError) else "无法启动或创建快捷方式。请检查 Edge、桌面同名快捷方式和启动助手.cmd。"
        alert(message)
        sys.exit(1)
