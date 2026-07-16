import * as vscode from 'vscode';
import { CodeReviewPanel } from './panel';
import { checkStatus } from './api';

export function activate(context: vscode.ExtensionContext) {
    console.log('[CodeReview] 插件已激活');

    // 注册侧边栏
    const panelProvider = new CodeReviewPanel(context.extensionUri);
    context.subscriptions.push(
        vscode.window.registerWebviewViewProvider(CodeReviewPanel.viewType, panelProvider)
    );

    // 注册命令：预测合并
    context.subscriptions.push(
        vscode.commands.registerCommand('codeReview.predict', async () => {
            const editor = vscode.window.activeTextEditor;
            if (!editor) {
                vscode.window.showErrorMessage('请先打开一个文件');
                return;
            }
            // 聚焦侧边栏
            await vscode.commands.executeCommand('workbench.view.extension.codeReviewSidebar');
            // 发送消息给侧边栏
            vscode.window.showInformationMessage('请在侧边栏中点击"预测合并结果"');
        })
    );

    // 注册命令：生成审查意见
    context.subscriptions.push(
        vscode.commands.registerCommand('codeReview.review', async () => {
            const editor = vscode.window.activeTextEditor;
            if (!editor) {
                vscode.window.showErrorMessage('请先打开一个文件');
                return;
            }
            await vscode.commands.executeCommand('workbench.view.extension.codeReviewSidebar');
            vscode.window.showInformationMessage('请在侧边栏中点击"生成审查意见"');
        })
    );

    // 注册命令：刷新
    context.subscriptions.push(
        vscode.commands.registerCommand('codeReview.refresh', async () => {
            try {
                const status = await checkStatus();
                const models = Object.entries(status.models)
                    .map(([k, v]) => `${k}: ${v ? '✅' : '❌'}`)
                    .join('\n');
                vscode.window.showInformationMessage(
                    `后端状态: 设备=${status.device}\n${models}`,
                    { modal: false }
                );
            } catch (e: any) {
                vscode.window.showErrorMessage(`后端连接失败: ${e.message}`);
            }
        })
    );

    // 状态栏
    const statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
    statusBar.text = "$(shield) Code Review";
    statusBar.command = 'codeReview.refresh';
    statusBar.tooltip = '点击查看模型状态';
    statusBar.show();
    context.subscriptions.push(statusBar);
}

export function deactivate() { }
