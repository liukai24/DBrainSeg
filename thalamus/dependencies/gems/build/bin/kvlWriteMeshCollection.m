function varargout = kvlWriteMeshCollection( varargin )
%
%

numberOfOutputs = 0;
if nargout > numberOfOutputs
  error( 'Too many outputs requested' )
end

output = cell( 1, numberOfOutputs );
[ output{:} ] = kvlGEMSMatlab( 'WriteMeshCollection', varargin{:} );

for i = 1 : nargout
  varargout{ i } = output{ i };
end
