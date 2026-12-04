import 'package:flutter/material.dart';

class SettingsPage extends StatelessWidget {
  const SettingsPage({super.key});

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Text('Settings',
            style: Theme.of(context)
                .textTheme
                .headlineSmall
                ?.copyWith(fontWeight: FontWeight.w800)),
        const SizedBox(height: 16),
        const Card(
          child: Column(
            children: [
              ListTile(
                leading: Icon(Icons.cloud_outlined),
                title: Text('Python API'),
                subtitle: Text('Not connected — demo mode'),
                trailing: Icon(Icons.circle, size: 12, color: Colors.orange),
              ),
              Divider(height: 1),
              ListTile(
                leading: Icon(Icons.account_balance_wallet_outlined),
                title: Text('Broker'),
                subtitle: Text('Manual execution only'),
              ),
              Divider(height: 1),
              ListTile(
                leading: Icon(Icons.notifications_outlined),
                title: Text('Notifications'),
                subtitle: Text('Configure signal alerts later'),
              ),
            ],
          ),
        ),
        const SizedBox(height: 12),
        Card(
          child: const ListTile(
            leading: Icon(Icons.security_outlined),
            title: Text('Safety'),
            subtitle: Text(
              'The mobile app is designed for signals and paper trading. '
              'It does not place automatic orders.',
            ),
          ),
        ),
      ],
    );
  }
}
