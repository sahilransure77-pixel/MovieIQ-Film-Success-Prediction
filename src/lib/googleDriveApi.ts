export interface DriveFileItem {
  id: string;
  name: string;
  mimeType: string;
  size?: string;
  modifiedTime?: string;
  webViewLink?: string;
}

export class DriveUnauthorizedError extends Error {
  constructor(message = 'Google Drive session expired. Please sign in again.') {
    super(message);
    this.name = 'DriveUnauthorizedError';
  }
}

async function handleDriveResponse(res: Response): Promise<Response> {
  if (res.status === 401) {
    throw new DriveUnauthorizedError();
  }
  if (!res.ok) {
    let detail = `Google Drive API error (${res.status})`;
    try {
      const json = await res.json();
      if (json?.error?.message) {
        detail = json.error.message;
      }
    } catch {
      // Ignore parse failure
    }
    throw new Error(detail);
  }
  return res;
}

export async function listDriveFiles(
  accessToken: string,
  options: { query?: string; filter?: 'all' | 'datasets' | 'folders'; pageSize?: number } = {}
): Promise<DriveFileItem[]> {
  const clauses: string[] = ['trashed = false'];

  if (options.filter === 'datasets') {
    clauses.push(
      "(mimeType = 'text/csv' or mimeType = 'application/vnd.google-apps.spreadsheet' or name contains '.csv')"
    );
  } else if (options.filter === 'folders') {
    clauses.push("mimeType = 'application/vnd.google-apps.folder'");
  }

  if (options.query && options.query.trim().length > 0) {
    const escaped = options.query.trim().replace(/'/g, "\\'");
    clauses.push(`name contains '${escaped}'`);
  }

  const params = new URLSearchParams({
    q: clauses.join(' and '),
    pageSize: String(options.pageSize ?? 25),
    orderBy: 'modifiedTime desc',
    fields: 'files(id, name, mimeType, size, modifiedTime, webViewLink)',
  });

  const res = await handleDriveResponse(
    await fetch(`https://www.googleapis.com/drive/v3/files?${params.toString()}`, {
      headers: { Authorization: `Bearer ${accessToken}` },
    })
  );

  const data = await res.json();
  return Array.isArray(data.files) ? data.files : [];
}

export async function downloadDriveCsvContent(
  accessToken: string,
  file: DriveFileItem
): Promise<string> {
  const isGoogleSheet = file.mimeType === 'application/vnd.google-apps.spreadsheet';
  const url = isGoogleSheet
    ? `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(file.id)}/export?mimeType=text/csv`
    : `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(file.id)}?alt=media`;

  const res = await handleDriveResponse(
    await fetch(url, {
      headers: { Authorization: `Bearer ${accessToken}` },
    })
  );
  return await res.text();
}

export async function uploadFileToDrive(
  accessToken: string,
  params: { name: string; mimeType: string; content: string }
): Promise<DriveFileItem> {
  const boundary = `movieiq_boundary_${Date.now()}`;
  const metadata = JSON.stringify({
    name: params.name,
    mimeType: params.mimeType,
  });

  const body =
    `--${boundary}\r\n` +
    `Content-Type: application/json; charset=UTF-8\r\n\r\n` +
    `${metadata}\r\n` +
    `--${boundary}\r\n` +
    `Content-Type: ${params.mimeType}\r\n\r\n` +
    `${params.content}\r\n` +
    `--${boundary}--`;

  const res = await handleDriveResponse(
    await fetch(
      'https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,mimeType,size,modifiedTime,webViewLink',
      {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${accessToken}`,
          'Content-Type': `multipart/related; boundary=${boundary}`,
        },
        body,
      }
    )
  );

  return await res.json();
}

export async function updateDriveFileContent(
  accessToken: string,
  fileId: string,
  mimeType: string,
  content: string
): Promise<DriveFileItem> {
  const res = await handleDriveResponse(
    await fetch(
      `https://www.googleapis.com/upload/drive/v3/files/${encodeURIComponent(
        fileId
      )}?uploadType=media&fields=id,name,mimeType,size,modifiedTime,webViewLink`,
      {
        method: 'PATCH',
        headers: {
          Authorization: `Bearer ${accessToken}`,
          'Content-Type': mimeType,
        },
        body: content,
      }
    )
  );

  return await res.json();
}

export async function deleteDriveFile(accessToken: string, fileId: string): Promise<void> {
  await handleDriveResponse(
    await fetch(`https://www.googleapis.com/drive/v3/files/${encodeURIComponent(fileId)}`, {
      method: 'DELETE',
      headers: { Authorization: `Bearer ${accessToken}` },
    })
  );
}
