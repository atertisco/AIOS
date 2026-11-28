// UdpChat: talk to AIOS over UDP.  usage: dotnet run -- [host] [port]     (defaults 127.0.0.1 9000)
// Each line you type is sent as one datagram; the reply streams back and ends with a single 0x04 byte.
using System.Net;
using System.Net.Sockets;
using System.Text;

Console.OutputEncoding = Encoding.UTF8;   // otherwise the Windows console shows non-ASCII letters as '?'
Console.InputEncoding = Encoding.UTF8;

string host = args.Length > 0 ? args[0] : "127.0.0.1";
int port = args.Length > 1 ? int.Parse(args[1]) : 9000;

using var udp = new UdpClient();
udp.Connect(host, port);
udp.Client.ReceiveTimeout = 120_000;   // gives up on a reply after 2 minutes without any datagram
var from = new IPEndPoint(IPAddress.Any, 0);

Console.WriteLine($"AIOS UDP chat -> {host}:{port}   (empty line quits)");
while (true)
{
    Console.Write("you> ");
    string? line = Console.ReadLine();
    if (string.IsNullOrEmpty(line)) break;
    byte[] msg = Encoding.UTF8.GetBytes(line + "\n");
    udp.Send(msg, msg.Length);
    try
    {
        while (true)
        {
            byte[] d = udp.Receive(ref from);
            if (d.Length == 1 && d[0] == 4) break;          // end of reply
            Console.Write(Encoding.UTF8.GetString(d));
        }
    }
    catch (SocketException e)
    {
        Console.Write($"[no reply: {e.SocketErrorCode}]");
    }
    Console.WriteLine();
}
