import * as vscode from 'vscode';

const BACKEND_URL = 'http://localhost:5000';

export interface PredictResult {
    prediction: 'MERGE' | 'NOT_MERGE' | 'ERROR' | 'UNKNOWN';
    confidence: number;
    model: string;
    risk_level: string;
    error?: string;
    raw_response?: string;
}

export interface ReviewResult {
    review: string;
    issues: string[];
    model: string;
    error?: string;
}

export interface BackendStatus {
    models: { [key: string]: boolean };
    device: string;
}

export async function getBackendUrl(): Promise<string> {
    const config = vscode.workspace.getConfiguration('codeReview');
    return config.get<string>('backendUrl') || BACKEND_URL;
}

async function fetchApi<T>(endpoint: string, body?: any): Promise<T> {
    const baseUrl = await getBackendUrl();
    const url = `${baseUrl}${endpoint}`;

    try {
        const options: RequestInit = {
            method: body ? 'POST' : 'GET',
            headers: { 'Content-Type': 'application/json' },
        };
        if (body) options.body = JSON.stringify(body);

        const resp = await fetch(url, options);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        return await resp.json();
    } catch (e: any) {
        throw new Error(`后端连接失败: ${e.message}`);
    }
}

export async function checkStatus(): Promise<BackendStatus> {
    return fetchApi<BackendStatus>('/api/status');
}

export async function predictMerge(
    code: string,
    title: string,
    description: string,
    model: string = 'llm'
): Promise<PredictResult> {
    return fetchApi<PredictResult>('/api/predict', { code, title, description, model });
}

export async function generateReview(
    code: string,
    title: string,
    description: string
): Promise<ReviewResult> {
    return fetchApi<ReviewResult>('/api/review', { code, title, description, model: 'llm' });
}

export async function saveHistory(record: any): Promise<any> {
    return fetchApi<any>('/api/history', record);
}

export async function getHistory(): Promise<any[]> {
    return fetchApi<any[]>('/api/history');
}
