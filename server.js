/**
 * server.js — XLEX AI Chatbot Backend
 * =====================================
 * Express server that:
 *  - Serves the frontend (index.html, chatbot.js, chatbot.css)
 *  - Proxies POST /chat → OpenAI GPT API
 *  - Keeps API key secure on the server side
 *  - Extracts text from PDFs using pdf-parse before sending to OpenAI
 *
 * Usage:
 *   npm install  (installs express, cors, dotenv, axios, pdf-parse)
 *   node server.js
 *   Open http://localhost:3000
 */

require('dotenv').config();

const express = require('express');
const cors    = require('cors');
const path    = require('path');
const axios   = require('axios');
const fs      = require('fs');

const app  = express();
const PORT = process.env.PORT || 3000;

// ── Middleware ──────────────────────────────────────────────
app.use(cors());
app.use(express.json({ limit: '50mb' }));  // large enough for PDFs + images

// Serve all static files from the same directory as server.js
app.use(express.static(path.join(__dirname)));

// ── System prompt ───────────────────────────────────────────
const SYSTEM_PROMPT = process.env.SYSTEM_PROMPT ||
  'You are a helpful EV battery expert assistant. Provide clear, accurate, and concise answers about electric vehicle batteries, including their chemistry, maintenance, lifespan, charging practices, and degradation factors. You can also read and analyse any files, PDFs, or images the user shares. Format your responses clearly with markdown when helpful.';

// ── Conversation context (in-memory, per-request) ───────────
const conversationHistory = new Map();

// ── PDF text extraction helper ──────────────────────────────
async function extractPdfText(base64Data) {
  try {
    // Dynamically require pdf-parse so server still starts if not installed
    const pdfParse = require('pdf-parse');
    const buffer   = Buffer.from(base64Data, 'base64');
    const result   = await pdfParse(buffer);
    return result.text || '';
  } catch (err) {
    console.warn('[Server] pdf-parse error:', err.message);
    // If pdf-parse is not installed, return a helpful message
    if (err.code === 'MODULE_NOT_FOUND') {
      return '[PDF_PARSE_NOT_INSTALLED]';
    }
    return '';
  }
}

// ── Build OpenAI content array from attachments ─────────────
// Processes each attachment:
//   Images → image_url block (GPT-4o-mini vision)
//   PDFs   → extracted text block (via pdf-parse)
//   Others → text note
async function buildContentWithAttachments(userText, attachments) {
  const content = [];

  for (const att of attachments) {
    const mime = att.mimeType || '';
    const name = att.name     || 'file';
    const data = att.data     || '';

    if (mime.startsWith('image/')) {
      // Vision: send as inline base64 image_url
      content.push({
        type: 'image_url',
        image_url: {
          url:    `data:${mime};base64,${data}`,
          detail: 'auto',
        },
      });

    } else if (mime === 'application/pdf') {
      // PDF: extract text on server side, send as text block
      const extracted = await extractPdfText(data);

      if (extracted === '[PDF_PARSE_NOT_INSTALLED]') {
        content.push({
          type: 'text',
          text: `[The user attached a PDF named "${name}" but the pdf-parse package is not installed on the server. Run: npm install pdf-parse]`,
        });
      } else if (extracted.trim().length > 0) {
        // Truncate to ~12000 chars to stay within token limits
        const truncated = extracted.length > 12000
          ? extracted.slice(0, 12000) + '\n\n[... PDF truncated for length ...]'
          : extracted;
        content.push({
          type: 'text',
          text: `The user attached a PDF named "${name}". Here is its extracted text:\n\n${truncated}`,
        });
      } else {
        content.push({
          type: 'text',
          text: `[The user attached a PDF named "${name}" but no readable text could be extracted — it may be a scanned image PDF.]`,
        });
      }

    } else if (
      mime === 'text/plain' ||
      mime === 'text/csv'   ||
      mime === 'text/markdown' ||
      name.match(/\.(txt|csv|md|json|js|ts|py|html|css|xml|yaml|yml)$/i)
    ) {
      // Plain text files: decode base64 and send as text
      try {
        const decoded = Buffer.from(data, 'base64').toString('utf8');
        const truncated = decoded.length > 12000
          ? decoded.slice(0, 12000) + '\n\n[... file truncated for length ...]'
          : decoded;
        content.push({
          type: 'text',
          text: `The user attached a file named "${name}". Here is its content:\n\n${truncated}`,
        });
      } catch (_) {
        content.push({ type: 'text', text: `[Attached file: "${name}" — could not decode content]` });
      }

    } else {
      // Unsupported type — at least tell the model the file exists
      content.push({
        type: 'text',
        text: `[The user attached a file named "${name}" (${mime || 'unknown type'}) — this file type cannot be read directly.]`,
      });
    }
  }

  // User's text message always comes last
  if (userText && userText.trim()) {
    content.push({ type: 'text', text: userText.trim() });
  } else if (content.length === 0) {
    content.push({ type: 'text', text: 'Please describe what you see.' });
  }

  return content;
}

// ── POST /chat  (SSE streaming) ─────────────────────────────
app.post('/chat', async (req, res) => {
  const { message, content, attachments, sessionId } = req.body;

  const hasText        = message     && typeof message === 'string' && message.trim();
  const hasContent     = Array.isArray(content)     && content.length > 0;
  const hasAttachments = Array.isArray(attachments) && attachments.length > 0;

  if (!hasText && !hasContent && !hasAttachments) {
    return res.status(400).json({ error: 'Message, content, or attachments are required.' });
  }

  if (!process.env.OPENAI_API_KEY) {
    return res.status(500).json({
      error: 'OPENAI_API_KEY is not set. Add it to your .env file.',
    });
  }

  // Get or create session history
  const sid = sessionId || 'default';
  if (!conversationHistory.has(sid)) {
    conversationHistory.set(sid, []);
  }
  const history = conversationHistory.get(sid);
  const recentHistory = history.slice(-10);

  // Build the user content for OpenAI:
  // Priority: if raw attachments are present, process them server-side (PDF extract etc.)
  // Otherwise fall back to the pre-built content array from the frontend,
  // or plain text as last resort.
  let userContent;

  if (hasAttachments) {
    // Server-side processing: extract PDF text, handle images, etc.
    userContent = await buildContentWithAttachments(message || '', attachments);
  } else if (hasContent) {
    // Frontend already built an OpenAI-compatible array (image_url blocks etc.)
    userContent = content;
  } else {
    // Plain text only
    userContent = message.trim();
  }

  // Build full messages array
  const messages = [
    { role: 'system', content: SYSTEM_PROMPT },
    ...recentHistory,
    { role: 'user', content: userContent },
  ];

  // ── Set SSE headers ──────────────────────────────────────
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders();

  try {
    const openaiResponse = await axios.post(
      'https://api.openai.com/v1/chat/completions',
      {
        model:       process.env.OPENAI_MODEL || 'gpt-4o-mini',
        messages,
        max_tokens:  2048,
        temperature: 0.7,
        stream:      true,
      },
      {
        headers: {
          'Authorization': `Bearer ${process.env.OPENAI_API_KEY}`,
          'Content-Type':  'application/json',
        },
        responseType: 'stream',
        timeout:      60000,
      }
    );

    let fullAnswer = '';

    openaiResponse.data.on('data', (chunk) => {
      const lines = chunk.toString().split('\n').filter(l => l.trim());
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6).trim();
        if (payload === '[DONE]') return;
        try {
          const parsed = JSON.parse(payload);
          const token  = parsed.choices?.[0]?.delta?.content;
          if (token) {
            fullAnswer += token;
            res.write(`data: ${JSON.stringify({ token })}\n\n`);
          }
        } catch (_) { /* skip malformed chunks */ }
      }
    });

    openaiResponse.data.on('end', () => {
      // Save plain text to history (never save base64 blobs)
      const historyText = hasText
        ? message.trim()
        : (hasAttachments ? attachments.map(a => `[file: ${a.name}]`).join(', ') : '[content]');
      history.push({ role: 'user',      content: historyText });
      history.push({ role: 'assistant', content: fullAnswer });
      res.write('data: [DONE]\n\n');
      res.end();
    });

    openaiResponse.data.on('error', (err) => {
      console.error('[Server] Stream error:', err.message);
      res.write(`data: ${JSON.stringify({ error: err.message })}\n\n`);
      res.end();
    });

  } catch (err) {
    console.error('[Server] OpenAI error:', err.response?.data || err.message);

    if (!res.headersSent) {
      if (err.response?.status === 401) {
        return res.status(401).json({ error: 'Invalid OpenAI API key.' });
      }
      if (err.response?.status === 429) {
        return res.status(429).json({ error: 'Rate limit reached. Please wait and try again.' });
      }
      if (err.code === 'ECONNABORTED') {
        return res.status(504).json({ error: 'Request timed out.' });
      }
      return res.status(500).json({
        error: err.response?.data?.error?.message || err.message || 'Internal server error',
      });
    }

    res.write(`data: ${JSON.stringify({ error: err.message })}\n\n`);
    res.end();
  }
});

// ── Health check ────────────────────────────────────────────
app.get('/health', (req, res) => {
  res.json({
    status:  'ok',
    model:   process.env.OPENAI_MODEL || 'gpt-4o-mini',
    port:    PORT,
    apiKey:  process.env.OPENAI_API_KEY ? '✓ Set' : '✗ Missing',
  });
});

// ── Catch-all → serve index.html ────────────────────────────
app.get('*', (req, res) => {
  const htmlPath = path.join(__dirname, 'index.html');
  fs.readFile(htmlPath, 'utf8', (err, html) => {
    if (err) { return res.status(500).send('Could not load index.html'); }
    if (!html.includes('src="app.js"') && !html.includes("src='app.js'")) {
      html = html.replace('</body>', '  <script src="app.js"></script>\n</body>');
    }
    res.setHeader('Content-Type', 'text/html');
    res.send(html);
  });
});

// ── Start ────────────────────────────────────────────────────
app.listen(PORT, () => {
  console.log(`\n✅ XLEX AI Server running at http://localhost:${PORT}`);
  console.log(`   Model:   ${process.env.OPENAI_MODEL || 'gpt-4o-mini'}`);
  console.log(`   API Key: ${process.env.OPENAI_API_KEY ? '✓ Loaded from .env' : '✗ NOT SET — add OPENAI_API_KEY to .env'}`);

  // Warn if pdf-parse is missing
  try {
    require('pdf-parse');
    console.log(`   PDF:     ✓ pdf-parse ready`);
  } catch (_) {
    console.warn(`   PDF:     ✗ pdf-parse not found — run: npm install pdf-parse`);
  }
  console.log('');
});