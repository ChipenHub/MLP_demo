export async function api(path, body) {
  const headers = { Accept: 'application/json' }
  const options = { headers }
  if (body !== undefined) {
    options.method = 'POST'
    headers['X-Workbench'] = '1'
    if (body instanceof FormData) options.body = body
    else {
      headers['Content-Type'] = 'application/json'
      options.body = JSON.stringify(body)
    }
  }
  const response = await fetch(`/api/${path}`, options)
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) throw Object.assign(new Error(payload.error || 'Request failed.'), { payload })
  return payload
}

export function message(error) {
  return error instanceof TypeError ? 'Connection failed.' : error.message
}

export function modelLink(id, evaluation = false) {
  return `#/models/${id}${evaluation ? '/evaluation' : ''}`
}
