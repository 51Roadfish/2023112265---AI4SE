import * as vscode from 'vscode';
import { predictMerge, generateReview, checkStatus, saveHistory, getHistory } from './api';

export class CodeReviewPanel implements vscode.WebviewViewProvider {
    public static readonly viewType = 'codeReviewPanel';
    private _view?: vscode.WebviewView;

    constructor(private readonly _extensionUri: vscode.Uri) {}

    resolveWebviewView(webviewView: vscode.WebviewView): void {
        this._view = webviewView;
        webviewView.webview.options = { enableScripts: true };
        webviewView.webview.html = this._getHtml();

        webviewView.webview.onDidReceiveMessage(async (message) => {
            const editor = vscode.window.activeTextEditor;
            if (!editor) {
                vscode.window.showErrorMessage('请先打开一个文件');
                return;
            }

            const code = editor.document.getText();
            const fileName = editor.document.fileName.split('/').pop() || editor.document.fileName;

            if (message.command === 'predict') {
                await this._runPredict(code, fileName);
            } else if (message.command === 'review') {
                await this._runReview(code, fileName);
            } else if (message.command === 'changeModel') {
                const config = vscode.workspace.getConfiguration('codeReview');
                await config.update('defaultModel', message.model, vscode.ConfigurationTarget.Global);
            }
        });
    }

    private async _runPredict(code: string, title: string) {
        this._postMessage({ command: 'setStatus', text: '正在预测...' });
        try {
            const config = vscode.workspace.getConfiguration('codeReview');
            const model = config.get<string>('defaultModel') || 'llm';
            const result = await predictMerge(code, title, '', model);

            await saveHistory({
                type: 'predict', model: result.model,
                prediction: result.prediction, confidence: result.confidence,
                title: title, time: new Date().toISOString()
            });

            this._postMessage({
                command: 'showPredictResult',
                prediction: result.prediction,
                confidence: result.confidence,
                risk: result.risk_level,
                model: result.model,
            });
        } catch (e: any) {
            this._postMessage({ command: 'showError', text: e.message });
        }
    }

    private async _runReview(code: string, title: string) {
        this._postMessage({ command: 'setStatus', text: '正在生成审查意见...' });
        try {
            const result = await generateReview(code, title, '');

            await saveHistory({
                type: 'review', model: result.model,
                review: result.review.slice(0, 100),
                title: title, time: new Date().toISOString()
            });

            this._postMessage({
                command: 'showReviewResult',
                review: result.review,
                issues: result.issues || [],
            });
        } catch (e: any) {
            this._postMessage({ command: 'showError', text: e.message });
        }
    }

    private _postMessage(message: any) {
        this._view?.webview.postMessage(message);
    }

    private _getHtml(): string {
        const nonce = getNonce();
        return `<!DOCTYPE html>
<html>
<head>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-${nonce}';">
<style>
body { font-family: -apple-system, sans-serif; padding: 8px; font-size: 13px; color: var(--vscode-editor-foreground); }
h3 { margin: 4px 0 8px 0; font-size: 14px; }
button { display: block; width: 100%; padding: 8px; margin: 4px 0; border: 1px solid var(--vscode-button-border);
  background: var(--vscode-button-background); color: var(--vscode-button-foreground); cursor: pointer; border-radius: 3px; }
button:hover { opacity: 0.9; }
.status { font-size: 12px; color: var(--vscode-descriptionForeground); margin: 8px 0; }
.result-box { padding: 8px; margin: 8px 0; border-radius: 4px; border: 1px solid var(--vscode-panel-border); }
.result-box.merge { border-left: 4px solid #2da44e; }
.result-box.not-merge { border-left: 4px solid #cf222e; }
.result-box.error { border-left: 4px solid #e6a700; }
.prediction { font-size: 18px; font-weight: bold; }
.confidence { font-size: 12px; color: var(--vscode-descriptionForeground); }
.model-tag { display: inline-block; padding: 2px 6px; border-radius: 3px; font-size: 11px; margin-top: 4px;
  background: var(--vscode-badge-background); color: var(--vscode-badge-foreground); }
.review-text { white-space: pre-wrap; font-size: 12px; line-height: 1.5; margin: 8px 0; }
select { width: 100%; padding: 4px; margin: 4px 0; background: var(--vscode-dropdown-background);
  color: var(--vscode-dropdown-foreground); border: 1px solid var(--vscode-dropdown-border); }
</style></head>
<body>
<h3>🔍 Code Review 助手</h3>
<label>预测模型:</label>
<select id="modelSelect">
  <option value="llm">大语言模型 (glm-5)</option>
  <option value="codebert">CodeBERT</option>
  <option value="rf">Random Forest</option>
  <option value="svm">SVM</option>
</select>
<button id="btnPredict">📊 预测合并结果</button>
<button id="btnReview">💬 生成审查意见</button>
<div id="status" class="status">就绪 ✓</div>
<div id="result"></div>
<script nonce="${nonce}">
const vscode = acquireVsCodeApi();
document.getElementById('btnPredict').addEventListener('click', () => {
    document.getElementById('result').innerHTML = '';
    document.getElementById('status').textContent = '请求中...';
    vscode.postMessage({ command: 'predict' });
});
document.getElementById('btnReview').addEventListener('click', () => {
    document.getElementById('result').innerHTML = '';
    document.getElementById('status').textContent = '请求中...';
    vscode.postMessage({ command: 'review' });
});
document.getElementById('modelSelect').addEventListener('change', () => {
    vscode.postMessage({ command: 'changeModel', model: document.getElementById('modelSelect').value });
});
window.addEventListener('message', event => {
    const msg = event.data;
    const rd = document.getElementById('result');
    const sd = document.getElementById('status');
    if (msg.command === 'setStatus') { sd.textContent = msg.text; }
    else if (msg.command === 'showPredictResult') {
        const cls = msg.prediction === 'MERGE' ? 'merge' : 'not-merge';
        rd.innerHTML = '<div class="result-box ' + cls + '"><div class="prediction">' + msg.prediction + '</div><div class="confidence">置信度: ' + (msg.confidence * 100).toFixed(1) + '%</div><div class="model-tag">' + msg.model + ' | 风险: ' + msg.risk + '</div></div>';
        sd.textContent = '预测完成';
    } else if (msg.command === 'showReviewResult') {
        let ih = '';
        if (msg.issues && msg.issues.length > 0) {
            ih = '<h4>审查要点:</h4>' + msg.issues.map(function(i) { return '<div class="issue-item">• ' + i + '</div>'; }).join('');
        }
        rd.innerHTML = '<div class="result-box merge"><div class="review-text">' + msg.review + '</div>' + ih + '</div>';
        sd.textContent = '审查完成';
    } else if (msg.command === 'showError') {
        rd.innerHTML = '<div class="result-box error">' + msg.text + '</div>';
        sd.textContent = '出错';
    }
});
</script>
</body></html>`;
    }
}

function getNonce(): string {
    let text = '';
    const charset = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
    for (let i = 0; i < 64; i++) text += charset.charAt(Math.floor(Math.random() * charset.length));
    return text;
}
