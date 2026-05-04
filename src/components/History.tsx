import { HistoryIcon, Trash2 } from 'lucide-react';
import { Card, CardContent } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import type { CaptionRecord } from '@/types';

interface HistoryProps {
  records: CaptionRecord[];
  onDelete: (id: string) => void;
}

export default function History({ records, onDelete }: HistoryProps) {
  return (
    <Card className="w-full">
      <CardContent className="p-6">
        <h2 className="text-xl font-semibold flex items-center gap-2 mb-4">
          <HistoryIcon className="w-5 h-5" />
          Recent History
        </h2>

        {records.length === 0 ? (
          <p className="text-sm text-muted-foreground text-center py-8">
            No captions yet. Upload an image to get started.
          </p>
        ) : (
          <div className="flex flex-col gap-3">
            {records.map((r) => (
              <div
                key={r.id}
                className="flex items-center gap-3 rounded-lg border p-3 hover:bg-muted/50 transition"
              >
                <img
                  src={r.imageDataUrl}
                  alt={r.imageName}
                  className="w-12 h-12 object-cover rounded-md shrink-0"
                />
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium truncate">"{r.caption}"</p>
                  <p className="text-xs text-muted-foreground mt-0.5">
                    {r.imageName} · {new Date(r.createdAt).toLocaleString()}
                  </p>
                </div>
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={() => onDelete(r.id)}
                  className="shrink-0"
                >
                  <Trash2 className="w-4 h-4 text-destructive" />
                </Button>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
