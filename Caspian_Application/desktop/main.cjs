const { app, BrowserWindow } = require('electron')
const { spawn } = require('child_process')
const http = require('http')
const path = require('path')
const fs = require('fs')

const APP_ROOT = path.resolve(__dirname, '..')
const API_PORT = 8010
const API_URL = `http://127.0.0.1:${API_PORT}`

let backendProc = null
let mainWindow = null

function findPython() {
  const candidates = [
    path.join(APP_ROOT, '.venv', 'bin', 'python'),
    path.join(APP_ROOT, '..', '.venv', 'bin', 'python'),
    'python3',
  ]
  for (const c of candidates) {
    if (c === 'python3' || fs.existsSync(c)) return c
  }
  return 'python3'
}

function checkBackend() {
  return new Promise((resolve) => {
    const req = http.get(`${API_URL}/api/status`, (res) => {
      res.resume()
      resolve(res.statusCode === 200)
    })
    req.on('error', () => resolve(false))
    req.setTimeout(800, () => {
      req.destroy()
      resolve(false)
    })
  })
}

async function ensureBackend() {
  if (await checkBackend()) {
    return
  }
  const py = findPython()
  backendProc = spawn(
    py,
    ['-m', 'uvicorn', 'api.server:app', '--host', '127.0.0.1', '--port', String(API_PORT)],
    {
      cwd: APP_ROOT,
      env: { ...process.env, PYTHONPATH: APP_ROOT },
      stdio: 'pipe',
    }
  )
  backendProc.stderr.on('data', (d) => process.stderr.write(d))

  for (let i = 0; i < 120; i++) {
    if (await checkBackend()) return
    await new Promise((r) => setTimeout(r, 250))
  }
  throw new Error(`Caspian backend did not start on ${API_URL}`)
}

function createWindow() {
  const iconPath = path.join(APP_ROOT, 'ui', 'public', 'logo-dark.png')
  mainWindow = new BrowserWindow({
    width: 1220,
    height: 820,
    minWidth: 920,
    minHeight: 620,
    title: 'CASPIAN',
    backgroundColor: '#000000',
    autoHideMenuBar: true,
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
    },
  })
  mainWindow.loadURL(API_URL)
  mainWindow.on('closed', () => {
    mainWindow = null
  })
}

app.whenReady().then(async () => {
  try {
    await ensureBackend()
    createWindow()
  } catch (err) {
    console.error(err)
    app.quit()
  }
})

app.on('window-all-closed', () => {
  if (backendProc) {
    backendProc.kill('SIGTERM')
    backendProc = null
  }
  app.quit()
})
