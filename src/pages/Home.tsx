import { useState, useEffect } from 'react';
import Upload from '@/components/Upload';
import CaptionDisplay from '@/components/CaptionDisplay';
import History from '@/components/History';
import type { CaptionRecord } from '@/types';

const STORAGE_KEY = 'caption_history';

function loadHistory(): CaptionRecord[] {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');
  } catch {
    return [];
  }
}

function saveHistory(records: CaptionRecord[]) {
  // Keep only last 20 to avoid filling up localStorage
  localStorage.setItem(STORAGE_KEY, JSON.stringify(records.slice(0, 20)));
}

export default function Home() {
  const [history, setHistory] = useState<CaptionRecord[]>(loadHistory);
  const [latest, setLatest] = useState<CaptionRecord | null>(null);

  useEffect(() => {
    saveHistory(history);
  }, [history]);

  const handleResult = (record: CaptionRecord) => {
    setLatest(record);
    setHistory((prev) => [record, ...prev]);
  };

  const handleDelete = (id: string) => {
    setHistory((prev) => prev.filter((r) => r.id !== id));
    if (latest?.id === id) setLatest(null);
  };

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b bg-card">
        <div className="max-w-3xl mx-auto px-4 py-5">
          <h1 className="text-2xl font-bold tracking-tight">ImageCaption AI</h1>
          <p className="text-sm text-muted-foreground">
            Upload an image and get an AI-generated caption instantly
          </p>
        </div>
      </header>

      <main className="max-w-3xl mx-auto px-4 py-8 space-y-6">
        <Upload onResult={handleResult} />
        {latest && <CaptionDisplay record={latest} />}
        <History records={history} onDelete={handleDelete} />
      </main>

      <footer className="border-t mt-12 py-6 text-center text-sm text-muted-foreground">
        Powered by Salesforce BLIP · No backend required
      </footer>
    </div>
  );
}
