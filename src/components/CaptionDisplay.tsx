import { Sparkles } from 'lucide-react';
import { Card, CardContent } from '@/components/ui/card';
import type { CaptionRecord } from '@/types';

interface CaptionDisplayProps {
  record: CaptionRecord;
}

export default function CaptionDisplay({ record }: CaptionDisplayProps) {
  return (
    <Card className="w-full border-primary/20">
      <CardContent className="p-6">
        <div className="flex items-center gap-2 mb-4">
          <Sparkles className="w-5 h-5 text-primary" />
          <h3 className="text-lg font-semibold">Generated Caption</h3>
        </div>

        <div className="flex gap-4 items-start">
          <img
            src={record.imageDataUrl}
            alt={record.imageName}
            className="w-32 h-32 object-cover rounded-lg shrink-0"
          />
          <div>
            <p className="text-xl leading-relaxed font-medium text-foreground">
              "{record.caption}"
            </p>
            <p className="mt-2 text-xs text-muted-foreground">
              {record.imageName} · {new Date(record.createdAt).toLocaleString()}
            </p>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
