/**
 * Generates a caption for an image using the free Pollinations.ai API.
 * No API key required, no CORS issues.
 */
export async function generateCaption(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();

    reader.onload = async () => {
      try {
        const base64 = (reader.result as string).split(',')[1];

        const response = await fetch('https://text.pollinations.ai/openai', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: 'openai',
            messages: [
              {
                role: 'user',
                content: [
                  {
                    type: 'image_url',
                    image_url: { url: `data:${file.type};base64,${base64}` },
                  },
                  {
                    type: 'text',
                    text: 'Describe this image in one concise sentence.',
                  },
                ],
              },
            ],
          }),
        });

        if (!response.ok) {
          throw new Error(`Request failed (${response.status})`);
        }

        const data = await response.json();
        const caption = data?.choices?.[0]?.message?.content?.trim();
        if (!caption) throw new Error('No caption returned.');
        resolve(caption);
      } catch (err: any) {
        reject(err);
      }
    };

    reader.onerror = () => reject(new Error('Failed to read image file.'));
    reader.readAsDataURL(file);
  });
}
