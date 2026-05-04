import React, { useCallback, useState } from 'react';
import { UploadCloud, Loader2, ImageIcon, X } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';
import { generateCaption } from '@/services/api';
import type { CaptionRecord } from '@/types';

interface UploadProps {
  onResult: (record: CaptionRecord) => void;
}

export default function Upload({ onResult }: UploadProps) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const reset = () => {
    setFile(null);
    setPreview(null);
    setError(null);
  };

  const handleFile = useCallback((f: File) => {
    const allowed = ['image/jpeg', 'image/png', 'image/webp'];
    if (!allowed.includes(f.type)) {
      setError('Only JPG, PNG, and WebP images are allowed.');
      return;
    }
    if (f.size > 5 * 1024 * 1024) {
      setError('Max file size is 5MB.');
      return;
    }
    setError(null);
    setFile(f);
    const reader = new FileReader();
    reader.onload = () => setPreview(reader.result as string);
    reader.readAsDataURL(f);
  }, []);

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragOver(false);
      if (e.dataTransfer.files?.[0]) handleFile(e.dataTransfer.files[0]);
    },
    [handleFile]
  );

  const handleSubmit = async () => {
    if (!file || !preview) return;
    setLoading(true);
    setError(null);
    try {
      const caption = await generateCaption(file);
      const record: CaptionRecord = {
        id: crypto.randomUUID(),
        imageName: file.name,
        imageDataUrl: preview,
        caption,
        createdAt: new Date().toISOString(),
      };
      onResult(record);
      reset();
    } catch (err: any) {
      setError(err.message || 'Failed to generate caption. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card className="w-full">
      <CardContent className="p-6">
        <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
          <ImageIcon className="w-5 h-5" />
          Upload Image
        </h2>

        <div
          onDrop={onDrop}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={(e) => { e.preventDefault(); setDragOver(false); }}
          className={[
            'border-2 border-dashed rounded-xl p-8 text-center transition-colors cursor-pointer',
            dragOver ? 'border-primary bg-primary/5' : 'border-muted-foreground/25 hover:border-primary/50',
          ].join(' ')}
          onClick={() => document.getElementById('image-input')?.click()}
        >
          <input
            id="image-input"
            type="file"
            accept="image/jpeg,image/png,image/webp"
            className="hidden"
            onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
          />
          {preview ? (
            <div className="relative inline-block">
              <img src={preview} alt="Preview" className="max-h-64 rounded-lg mx-auto object-contain" />
              <button
                onClick={(e) => { e.stopPropagation(); reset(); }}
                className="absolute -top-2 -right-2 bg-destructive text-destructive-foreground rounded-full p-1 hover:scale-110 transition"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          ) : (
            <div className="flex flex-col items-center gap-3 text-muted-foreground">
              <UploadCloud className="w-10 h-10" />
              <p className="font-medium">Drag & drop an image here</p>
              <p className="text-sm">or click to browse</p>
              <p className="text-xs opacity-70">JPG, PNG, WebP · Max 5MB</p>
            </div>
          )}
        </div>

        {error && <p className="mt-3 text-sm text-destructive font-medium">{error}</p>}

        <div className="mt-4 flex justify-end">
          <Button onClick={handleSubmit} disabled={!file || loading}>
            {loading ? (
              <>
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                Generating Caption...
              </>
            ) : (
              'Generate Caption'
            )}
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}
