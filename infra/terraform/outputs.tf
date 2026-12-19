output "server_ip" {
  description = "Public IPv4 of the k3s node."
  value       = hcloud_server.k3s.ipv4_address
}

output "kubeconfig_command" {
  description = "Fetches a kubeconfig for this cluster to ./kubeconfig."
  value       = "ssh root@${hcloud_server.k3s.ipv4_address} cat /etc/rancher/k3s/k3s.yaml | sed 's/127.0.0.1/${hcloud_server.k3s.ipv4_address}/' > kubeconfig"
}

output "bucket" {
  description = "R2 bucket name."
  value       = cloudflare_r2_bucket.data.name
}

output "r2_endpoint" {
  description = "S3-compatible endpoint of the bucket."
  value       = "https://${var.cloudflare_account_id}.r2.cloudflarestorage.com"
}
